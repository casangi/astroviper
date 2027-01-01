"""The Taylor terms of a continuum image as the sections of its report take them.

A continuum image has Taylor terms in the place of channels
(:mod:`~astroviper.processing_functions.image_analysis.taylor_terms`): its report has the
sections of the other imaging reports with the axis ``taylor_term``
(:mod:`~astroviper.distributed_applications.imaging.reports_generation.run_images`).
"""

from __future__ import annotations

import copy
from functools import cached_property
from typing import NamedTuple

import numpy as np

from astroviper.distributed_applications.imaging.reports_generation.known_sky_report import (
    KnownSkyComparison,
)
from astroviper.distributed_applications.imaging.reports_generation.run_images import (
    robust_rms,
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
# What the Taylor terms leave of the spectra of the known sky is told from this part of its
# brightest pixel on: less is the rounding.
_LEAST_REMAINDER = 1e-6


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
    normalization: object = None
    weight_sums: object = None
    processing_function_threads: int = 1

    @property
    def reference_frequency(self):
        """In Hz."""
        return float(self.image_params["reference_frequency"])

    @property
    def n_taylor_terms(self):
        """The number of Taylor terms."""
        return int(self.image_params["n_taylor_terms"])

    @property
    def has_weight(self):
        """Which channels have a visibility with a weight, ``[n_frequency]`` of bool; all
        of them if the run did not record the weights."""
        if not self.are_recorded:
            return np.ones(len(self.frequency), dtype=bool)
        return (self.weights > 0).any(axis=1)

    @property
    def x(self):
        """The variable of the Taylor terms at each channel."""
        from astroviper.processing_functions.image_analysis.taylor_terms import (
            taylor_variable,
        )

        if self.normalization is not None:
            return self.normalization.TAYLOR_VARIABLE.values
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
        ``[n_frequency, n_distance]``.

        Parameters
        ----------
        distance : numpy.ndarray, [n_distance]
        """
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
    normalization = return_dict.get("taylor_normalization_xds")
    if normalization is not None:
        # These are fractions of the band's weight. The noise comes from
        # the local moments of all channels, independently of these fractions.
        weights = np.broadcast_to(
            normalization.CHANNEL_WEIGHT.values[:, None],
            (normalization.sizes["image_channel"], len(stokes)),
        )
        return ContinuumChannels(
            normalization.MEAN_FREQUENCY.values,
            weights,
            np.full_like(weights, np.nan),
            True,
            "mvc",
            "local_beam_moments",
            image_params,
            normalization,
            return_dict.get("weight_sums_xds"),
        )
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


def taylor_images(
    image,
    deconvolver,
    primary_beam_limit,
    continuum_mode,
    *,
    normalization=None,
    processing_function_threads=1,
):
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
    normalization : xarray.Dataset, optional
        Local Taylor moments of an image with antenna beam models.
    processing_function_threads : int, optional
        Threads used to solve for residual terms.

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
    images = images.assign_coords({**axes, "frequency": _reference_frequency_of(image)})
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
        if normalization is None and "SKY_RESIDUAL" in image:
            residual = DECONVOLVERS[deconvolver].prepare_restoration(
                image["SKY_RESIDUAL"], psf
            )
            images["SKY_RESIDUAL"] = residual
    if normalization is not None and "SKY_RESIDUAL" in image:
        import xarray as xr

        from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
            principal_taylor_residual,
        )

        # Solve the equations in each pixel, also if no PSF was kept.
        # A lazy store reads just the terms of one polarization at a time.
        dims = ["taylor_term", "l", "m"]
        moments = image["SKY_RESIDUAL"]
        if moments.chunks is not None:
            moments = moments.chunk({"polarization": 1, **dict.fromkeys(dims, -1)})
        residual = xr.apply_ufunc(
            principal_taylor_residual,
            moments,
            input_core_dims=[dims],
            output_core_dims=[dims],
            kwargs={
                "l": image.l.values,
                "m": image.m.values,
                "taylor_normalization_xds": normalization,
                "from_moments": True,
                "processing_function_threads": processing_function_threads,
            },
            dask="parallelized",
            vectorize=True,
            output_dtypes=[moments.dtype],
        ).transpose(*moments.dims)
        if "N_TAYLOR_TERMS" in image:
            residual = residual.where(image.taylor_term < image.N_TAYLOR_TERMS)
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
        for name, levels in (
            ("mad_sigma", noise.levels),
            ("sensitivity", noise.calculated_levels),
        ):
            if levels is not None:
                residual[name] = levels.drop_vars(["taylor_term", "polarization"])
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
    frequency = [_reference_frequency_of(image)]
    return {
        key: found.assign_coords(frequency=frequency)
        for key, found in statistics.items()
    }


def _plane_statistics(planes, names, primary_beam_limit):
    """The statistics of some images with the dimension ``channel``, which are those of a
    cube with the dimension ``frequency``. Of each image one plane at a time is in memory."""
    import xarray as xr

    from astroviper.processing_functions.image_analysis.plane_statistics import (
        calculate_plane_statistics,
    )

    cube = planes.drop_vars(["frequency", "channel"], errors="ignore")
    cube = cube.rename_dims(channel="frequency").transpose(
        "time", "frequency", "polarization", "l", "m"
    )
    cube = cube.assign_coords(frequency=np.arange(cube.sizes["frequency"]))
    of_channels = [
        [
            calculate_plane_statistics(
                cube.isel(frequency=[channel], polarization=[stokes]).compute(),
                [name.lower() for name in names],
                primary_beam_limit=primary_beam_limit,
            )
            for stokes in range(cube.sizes["polarization"])
        ]
        for channel in range(cube.sizes["frequency"])
    ]
    return {
        key: xr.combine_nested(
            [[of_plane[key] for of_plane in of_stokes] for of_stokes in of_channels],
            concat_dim=["frequency", "polarization"],
            combine_attrs="override",
        )
        for key in of_channels[0][0]
    }


def _reference_frequency_of(image):
    """The reference frequency (Hz) of a continuum image."""
    if image.sizes.get("frequency") == 1:
        return float(image["frequency"].values[0])
    for owner in (image, *image.data_vars.values()):
        if "reference_frequency" in owner.attrs:
            return float(owner.attrs["reference_frequency"])
    return np.nan


class TaylorNoise:
    """The noise of the Taylor terms of an image.

    The robust rms of the residual gives the noise of each term; that of the residual at
    the restoring beam gives the noise of the restored terms. How the noises of two terms
    depend on each other, and how the noise of an MVC image changes with the place, follows
    from the weights and the primary beams of the channels
    (:func:`~astroviper.processing_functions.image_analysis.taylor_terms.taylor_noise_covariance`).
    It is a class because the opened images and what was measured on them belong together:
    each noise is measured once.

    Parameters
    ----------
    images : xarray.Dataset
        From :func:`taylor_images`, with ``SKY_RESIDUAL``.
    channels : ContinuumChannels
    primary_beam_limit : float
    restored_noise : RestoredNoise, optional
        Of a run that got a ``restoring_beam``
        (:class:`~astroviper.distributed_applications.imaging.reports_generation.restored_noise.RestoredNoise`).

    Attributes
    ----------
    levels : xarray.DataArray
        The noise of the residual of each term in Jy/beam, for an MVC image in the centre
        of the primary beam, with the dimensions ``(time, taylor_term, polarization)``.
    restored_levels : xarray.DataArray
        That of the restored image; the same without a ``restored_noise``.
    calculated : numpy.ndarray, [n_stokes, n_taylor_terms, n_taylor_terms]
        The covariance that the weights give there, in (Jy/beam)**2 if the run recorded
        them.
    calculated_levels : xarray.DataArray or None
        The noise of the residual of each term that the weights give, as ``levels``;
        ``None`` if the run did not record them.

    Notes
    -----
    The correlation of two terms is that of all uv samples, also for a restored image with
    a larger beam. There the long baselines count less, and with them the high frequencies.
    With a beam 1.7 times the fitted one the noises of terms 0 and 1 of an MFS image had a
    correlation of -0.2 instead of 0, which changes the error of a spectral index of -1 by
    3 %.
    """

    def __init__(self, images, channels, primary_beam_limit, restored_noise=None):
        import xarray as xr

        from astroviper.processing_functions.image_analysis.taylor_terms import (
            taylor_noise_covariance,
        )

        self.images = images.isel(time=0)
        self.channels = channels
        self.primary_beam_limit = primary_beam_limit
        self.stokes = [str(label) for label in images["polarization"].values]
        if channels.normalization is not None:
            sigma = channels.normalization.SMALLEST_TERM_NOISE.values
            self.calculated = np.broadcast_to(
                np.diag(sigma**2), (len(self.stokes), len(sigma), len(sigma))
            )
        else:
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

        def levels_of(plane_of):
            """The robust rms of the planes ``plane_of(term, index)``."""
            levels = [
                [
                    robust_rms(self._flat(plane_of(term, index), term, index))
                    for index in range(len(self.stokes))
                ]
                for term in range(len(terms))
            ]
            return xr.DataArray(
                [levels],
                dims=("time", "taylor_term", "polarization"),
                coords={"taylor_term": terms, "polarization": self.stokes},
            )

        self.levels = self.restored_levels = levels_of(self._residual)
        self.calculated_levels = None
        if channels.are_recorded:
            of_terms = np.sqrt(np.diagonal(self.calculated, axis1=1, axis2=2)).T
            self.calculated_levels = self.levels.copy(data=of_terms[None])
        # All terms have the same beam.
        if (
            restored_noise is not None
            and restored_noise.beam_of_residual(0) is not None
        ):
            self.restored_levels = levels_of(restored_noise.residual)

    def with_levels(self, stokes, levels):
        """A copy with other ``restored_levels`` of some planes.

        Parameters
        ----------
        stokes : list of str
        levels : numpy.ndarray, [n_taylor_terms, n_stokes]
            In Jy/beam.

        Returns
        -------
        TaylorNoise
        """
        noise = copy.copy(self)
        noise.restored_levels = self.restored_levels.copy(deep=True)
        noise.restored_levels.loc[{"polarization": stokes}] = levels[np.newaxis]
        return noise

    def _residual(self, term, index):
        plane = self.images["SKY_RESIDUAL"].isel(taylor_term=term, polarization=index)
        return plane.transpose("l", "m").values

    def flat_residual(self, term, index):
        """The residual of a term and of the Stokes plane ``index``, divided by the noise
        that it has at each pixel as a part of that in the centre; NaN where the primary
        beam is not above the limit.

        Parameters
        ----------
        term, index : int
        """
        return self._flat(self._residual(term, index), term, index)

    def _flat(self, plane, term, index):
        """A plane of a term divided by its noise as a part of that in the centre."""
        if "PRIMARY_BEAM" not in self.images:
            return plane
        with np.errstate(invalid="ignore"):
            return self._inside(plane) / np.sqrt(self._shape(term, term, index))

    def covariance(self, term, other, stokes, corrected):
        """The covariance of the noise of two Taylor terms of the restored image in
        (Jy/beam)**2; that of a term with itself is the square of its noise.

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
        beam = self.beam_polynomial() if corrected else None
        if beam is not None:
            from astroviper.processing_functions.image_analysis.taylor_terms import (
                covariance_after_beam_division,
            )

            terms = range(self.channels.n_taylor_terms)
            apparent = [[self._apparent(i, j, stokes) for j in terms] for i in terms]
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                covariance = covariance_after_beam_division(apparent, beam, term, other)
            # The division has a result down to the limit of its own beam, term 0.
            return np.where(beam[0] >= self.primary_beam_limit, covariance, np.nan)
        covariance = self._apparent(term, other, stokes)
        if not corrected or "PRIMARY_BEAM" not in self.images:
            return self._inside(covariance) if np.ndim(covariance) else covariance
        with np.errstate(divide="ignore", invalid="ignore"):
            covariance = covariance / self._primary_beam() ** 2
        return self._inside(covariance)

    def beam_polynomial(self):
        """The Taylor terms ``[n_taylor_terms, n_l, n_m]`` of the primary beam, by which
        the terms of an MFS image are divided; ``None`` for an MVC image, whose terms have
        one primary beam, or if the run did not keep them."""
        if (
            self.channels.continuum_mode != "mfs"
            or "PRIMARY_BEAM_TAYLOR" not in self.images
        ):
            return None
        beam = self.images["PRIMARY_BEAM_TAYLOR"].isel(polarization=0)
        return beam.transpose("taylor_term", "l", "m").values

    def _inside(self, values):
        """Values at the pixels, NaN where the primary beam is not above its limit."""
        return np.where(self._primary_beam() > self.primary_beam_limit, values, np.nan)

    def _apparent(self, term, other, stokes):
        """The covariance for the image that is not corrected for the primary beam."""
        levels = self.restored_levels.isel(time=0).sel(polarization=stokes)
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
        if self.channels.normalization is not None:
            from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
                taylor_covariance_plane,
            )

            # Only keep the last plane. All Stokes planes share the noise
            # profile of I up to the contribution from leakage.
            key = term, other
            if key not in self._profiles:
                self._profiles.clear()
                self._profiles[key] = (
                    taylor_covariance_plane(
                        self.channels.normalization,
                        self.images.l.values,
                        self.images.m.values,
                        term,
                        other,
                        self.channels.processing_function_threads,
                    )
                    / unit
                )
            return self._profiles[key]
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
            parts = [terms for terms in self.terms if terms is not None]
            left = max(terms.remainder[self.first_plane] for terms in parts)
            brightest = max(
                np.abs(terms.values[0, self.first_plane]).max(initial=0.0)
                for terms in parts
            )
            if left > _LEAST_REMAINDER * brightest:
                self.notes.append(_what_the_polynomial_leaves(left / brightest))

    @property
    def frequency_of_the_channels(self):
        """The frequencies (Hz) of the channels at which the known sky is taken."""
        return self.channels.frequency

    @property
    def is_apparent(self):
        """Whether the image is compared with the true sky times the primary beam. The
        terms of an MFS image hold the primary beams of the channels, also if the run did
        not keep the primary beam."""
        is_mfs = self.channels.continuum_mode == "mfs"
        return not self.corrected and (is_mfs or "PRIMARY_BEAM" in self.images)

    @property
    def known_sky_text(self):
        """What the terms of the known sky are, in words."""
        n_channels = np.count_nonzero(self.channels.has_weight)
        is_mfs = self.channels.continuum_mode == "mfs"
        what = "true sky"
        weights = "with the weights of the channels"
        if self.channels.normalization is not None:
            weights = (
                "using the local Mueller matrices at the mean frequencies of the data"
            )
        elif not is_mfs:
            weights += " and of their primary beams"
        elif self.is_apparent:
            what += " times the primary beam"
        # The restored terms of a corrected MFS image are not fitted to the sky itself.
        is_divided = is_mfs and self.corrected
        as_fitted = "" if is_divided else ", as in the deconvolution"
        if self.n_channels == 1:
            text = (
                f"One Taylor term cannot describe a spectrum: it is compared with the "
                f"mean of the {what} at the frequencies of the {n_channels} channels, "
                f"{weights}{as_fitted}."
            )
            they_are = "It is"
        else:
            text = (
                f"The true Taylor terms are the polynomial of {self.n_channels} terms "
                f"that is nearest to the spectrum of the {what} at the frequencies of the "
                f"{n_channels} channels, {weights}{as_fitted}."
            )
            they_are = "They are"
        if self.is_apparent and not is_mfs:
            text += f" {they_are} multiplied by the mean primary beam of the channels."
        text += f" {they_are} convolved with the restoring beam."
        if is_divided:
            text += (
                (
                    " The restored image is the mean of the channels divided by the mean of "
                    "their primary beams: this is not exact"
                    if self.n_channels == 1
                    else " The restored terms are the quotient of two fitted polynomials, "
                    "those of the image and of the primary beam: this is not exact"
                )
                + " away from the centre of the primary beam, and F holds this error, too."
            )
        return text

    @cached_property
    def terms(self):
        """The terms of the known sky, a tuple of two
        :class:`~astroviper.processing_functions.image_analysis.taylor_terms.SkyTaylorTerms`:
        those of its pixels and those of its listed point sources, a list
        ``[n_stokes, n_source, 1]`` in the place of an image; ``None`` without a list."""
        margin = self.margin_of_unknown_pixels(0)
        # All terms have the same restoring beam.
        grid = self._pixels(0, around=True)
        l, m = grid["l"].values, grid["m"].values  # noqa: E741
        self._is_known = np.ones((len(l), len(m)), dtype=bool)

        def planes_of(channel):
            planes = self.plane_of_the_known_sky(channel, grid, margin)
            # A term needs all channels.
            self._is_known &= planes["is_known"].values
            return planes.values

        of_pixels = self._terms_of(
            planes_of, lambda pixels: (l[pixels[0]], m[pixels[1]])
        )
        first = self.point_sources_at(0, grid)
        if first is None:
            return of_pixels, None

        def flux_of(channel):
            sources = self.point_sources_at(channel, grid)
            if not np.array_equal(sources.places, first.places):
                raise ValueError(
                    "The listed point sources of the known sky have other places in other "
                    "channels, and no Taylor terms."
                )
            return sources.flux[..., None]

        return of_pixels, self._terms_of(
            flux_of, lambda pixels: first.places[pixels[0]].T
        )

    def _terms_of(self, known_sky_of, places_of):
        """The terms of a part of the known sky, which ``known_sky_of(channel)`` gives.
        ``places_of(pixels)`` gives both direction cosines of each place."""
        if self.channels.normalization is not None:
            from astroviper.processing_functions.imaging.normalization.taylor_terms_of_sky import (
                known_sky_terms,
            )

            return known_sky_terms(
                known_sky_of,
                places_of,
                self.stokes,
                self.channels.image_params["phase_direction"],
                self.channels.weight_sums,
                self.channels.normalization,
            )

        from astroviper.processing_functions.image_analysis.taylor_terms import (
            known_sky_taylor_terms,
        )

        grid = self._pixels(0, around=True)
        farthest = np.hypot(*(np.abs(grid[axis].values).max() for axis in ("l", "m")))
        radii = np.linspace(0.0, farthest, _N_RADII)
        beams = self.channels.primary_beam(radii)
        return known_sky_taylor_terms(
            known_sky_of,
            lambda channel, pixels: np.interp(
                np.hypot(*places_of(pixels)), radii, beams[channel]
            ),
            self.channels.frequency,
            self.channels.weights,
            reference_frequency=self.channels.reference_frequency,
            n_taylor_terms=self.n_channels,
            continuum_mode=self.channels.continuum_mode,
            apparent=not self.corrected,
            mvc_model_update_approximation=self.channels.mvc_model_update_approximation,
            primary_beam_limit=self.primary_beam_limit,
        )

    def known_sky_plane(self, channel, stokes=None, around=False):
        """A Taylor term of the known sky, before the convolution, without the listed point
        sources.

        Parameters
        ----------
        channel : int
            The number of the term.
        stokes : list of str, optional
            Only these planes.
        around : bool, optional
            As for a channel.
        """
        import xarray as xr

        values = self.terms[0].planes(channel)  # before its pixels are known
        grid = self._pixels(0, around=True)
        planes = xr.DataArray(
            values,
            dims=("polarization", "l", "m"),
            coords={
                "polarization": self.stokes,
                "l": grid["l"].values,
                "m": grid["m"].values,
                "is_known": (("l", "m"), self._is_known),
            },
        )
        if stokes is not None:
            planes = planes.sel(polarization=stokes)
        return planes if around else planes.isel(self._pixels_of_the_image(grid))

    def _pixels_of_the_image(self, grid):
        """The pixels of the image in a ``grid`` that has some around them, ``{"l": slice,
        "m": slice}``."""
        from astroviper.processing_functions.image_analysis.known_sky_comparison import (
            shared_pixels,
        )

        return {
            axis: shared_pixels(values, grid[axis].values)[1]
            for axis, values in (("l", self.l), ("m", self.m))
        }

    def known_point_sources(self, channel, stokes=None, around=False):
        """The listed point sources of the known sky with the flux of a Taylor term, or
        ``None``.

        Parameters
        ----------
        channel : int
            The number of the term.
        stokes : list of str, optional
            Only these planes.
        around : bool, optional
            As for a channel.
        """
        terms = self.terms[1]
        if terms is None:
            return None
        kept = [self.stokes.index(label) for label in stokes or self.stokes]
        grid = self._pixels(0, around=True)
        sources = self.point_sources_at(0, grid)
        flux = terms.planes(channel)[kept, :, 0]
        if around:
            return sources._replace(flux=flux)
        ends = np.array(
            [(at.start, at.stop) for at in self._pixels_of_the_image(grid).values()]
        )
        pixels = sources.pixels - ends[:, 0]
        is_inside = np.all((pixels >= 0) & (sources.pixels < ends[:, 1]), axis=1)
        return type(sources)(
            flux[:, is_inside], sources.places[is_inside], pixels[is_inside]
        )

    def compare(self, channel, stokes=None, **options):
        """The comparison of one Taylor term.

        The terms of an MFS image and those of the known sky hold the same power of the
        primary beam already. The errors are parts of the peak of term 0, of all its
        planes, which is compared first.

        Parameters
        ----------
        channel : int
            The number of the term.
        stokes : list of str, optional
        **options
            As for a channel.
        """
        is_mvc = self.channels.continuum_mode == "mvc"
        comparison = super().compare(
            channel, stokes, peak=self.peak, apply_primary_beam=is_mvc, **options
        )
        if self.peak is None and stokes is None:
            self.peak = float(comparison["PEAK"])
        return comparison

    def level_of_known_sky(self, channel):
        """The primary beam that multiplies a term of the known sky in the comparison, or
        ``None``: the terms for an MFS image hold it already.

        Parameters
        ----------
        channel : int
            The number of the term.
        """
        if self.channels.continuum_mode == "mfs":
            return None
        return super().level_of_known_sky(channel)

    def _choose_images(self):
        if not super()._choose_images():
            return False
        if self.noise_model is not None and not self.is_without_noise:
            levels = self.noise_of_errors
            self.noise_model = self.noise_model.with_levels(self.stokes, levels)
        if self.channels.continuum_mode == "mfs" and self.corrected:
            self._correct_the_model()
        return True

    def _correct_the_model(self):
        """Divide the model of an MFS image by the polynomial of the primary beam, as the
        restore divides the image."""
        from astroviper.processing_functions.imaging.imaging_conclude.restore import (
            divide_taylor_polynomials,
        )

        self.images = self.images.drop_vars("SKY_MODEL", errors="ignore")
        if {"SKY_MODEL", "PRIMARY_BEAM_TAYLOR"} <= set(self.img_xds):
            corrected = divide_taylor_polynomials(
                self.img_xds["SKY_MODEL"],
                self.img_xds["PRIMARY_BEAM_TAYLOR"],
                self.primary_beam_limit,
                outside_value=0.0,
            )
            self.images["SKY_MODEL"] = corrected.isel(time=0)

    def _keep_planes(self, stokes):
        kept = [self.stokes.index(label) for label in stokes]
        self.channels = self.channels._replace(
            weights=self.channels.weights[:, kept], noise=self.channels.noise[:, kept]
        )
        super()._keep_planes(stokes)

    def _bright_channels(self):
        # The errors of all terms are parts of the peak of term 0.
        return np.broadcast_to(
            super()._bright_channels()[0], self.statistics.sizes[self.axis]
        )

    def _choose_channels(self):
        self.brightest = self.worst = 0

    def _channel_of_the_flux(self):
        distance = np.abs(self.channels.frequency - self.channels.reference_frequency)
        return int(np.argmin(distance))


def _what_the_polynomial_leaves(part):
    """The note on how well the Taylor terms can describe the known sky. ``part`` is what
    they leave of its brightest pixel."""
    from astroviper.distributed_applications.reports.figure_style import part_text

    return (
        "The spectra of the true sky are not exactly polynomials: the true Taylor terms "
        f"leave at most {part_text(part)} of its brightest pixel (the rms over the "
        "channels). This is no error of the image, and not in F."
    )


class SpectralIndex(NamedTuple):
    """The spectral index of a Taylor image and its error from the noise.

    Attributes
    ----------
    value, error : numpy.ndarray
        The index over the band
        (:func:`~astroviper.processing_functions.image_analysis.taylor_terms.spectral_index_of_terms`)
        and one standard deviation of it; NaN where term 0 is not brighter than
        :data:`INDEX_TIMES_NOISE` times its noise, or where the error is above
        :data:`LARGEST_INDEX_ERROR`.
    why_unknown : str
        If no pixel has an index: why, a sentence. Else empty.
    is_of_sky : bool
        False for the index of the sky times the primary beam: that of an MFS image which
        is not corrected for the primary beam, if the run did not keep the polynomial of
        this beam.
    """

    value: np.ndarray
    error: np.ndarray
    why_unknown: str
    is_of_sky: bool

    @property
    def name(self):
        """What it is, in words."""
        return "spectral index" + (
            "" if self.is_of_sky else " of the sky times the primary beam"
        )


def spectral_index(terms, noise, stokes, corrected, pixels=(slice(None),) * 2):
    """The spectral index of a Taylor image and its error from the noise.

    Parameters
    ----------
    terms : list of numpy.ndarray
        All Taylor terms of one Stokes plane in Jy/beam, at some pixels.
    noise : TaylorNoise
        Of the image.
    stokes : str
        The Stokes plane.
    corrected : bool
        Whether the terms are corrected for the primary beam.
    pixels : tuple, optional
        Which pixels ``(l, m)`` of the image these are, two slices or two arrays of
        numbers; all of them by default.

    Returns
    -------
    SpectralIndex
        Its arrays have the shape of the terms.
    """
    from astroviper.distributed_applications.reports.figure_style import (
        number_text,
        part_text,
    )
    from astroviper.processing_functions.image_analysis.taylor_terms import (
        error_of_the_spectral_index,
        spectral_index_of_terms,
    )

    channels = noise.channels
    if channels.normalization is not None:
        products = noise.images
        empty = np.full_like(terms[0], np.nan)
        if stokes != "I" or not {"ALPHA", "ALPHA_ERROR"} <= set(products):
            return SpectralIndex(
                empty,
                empty,
                "The Stokes I index and its error were not retained.",
                True,
            )
        alpha, error = (
            products[name].sel(polarization="I").transpose("l", "m").values[pixels]
            for name in ("ALPHA", "ALPHA_ERROR")
        )
        used = np.isfinite(terms[0]) & np.isfinite(alpha) & np.isfinite(error)
        why = (
            "" if used.any() else "No pixel has a reliable fit for the spectral index."
        )
        return SpectralIndex(
            np.where(used, alpha, np.nan), np.where(used, error, np.nan), why, True
        )
    is_mfs = channels.continuum_mode == "mfs"
    has_polynomial = noise.beam_polynomial() is not None
    terms = _terms_of_the_sky(terms, noise, corrected, pixels)

    def covariance(term, other):
        of_image = noise.covariance(
            term, other, [stokes], corrected or (is_mfs and has_polynomial)
        )
        return of_image[pixels] if np.ndim(of_image) else of_image

    with np.errstate(divide="ignore", invalid="ignore"):
        is_bright = terms[0] > INDEX_TIMES_NOISE * np.sqrt(covariance(0, 0))

    # Only the bright pixels of the other terms and covariances stay in memory.
    def of_bright(values):
        return values[is_bright] if np.ndim(values) else values

    x = channels.x[channels.has_weight]
    bright, orders = [of_bright(term) for term in terms], range(len(terms))
    matrix = [
        [of_bright(covariance(i, j)) if i <= j else None for j in orders]
        for i in orders
    ]
    matrix = [[matrix[min(i, j)][max(i, j)] for j in orders] for i in orders]
    value, error = (np.full(np.shape(terms[0]), np.nan) for _ in range(2))
    value[is_bright] = spectral_index_of_terms(bright, x)
    error[is_bright] = error_of_the_spectral_index(bright, x, matrix)
    is_known = error <= LARGEST_INDEX_ERROR  # false for NaN
    why_unknown = ""
    if not is_bright.any():
        why_unknown = "No source is bright enough for a spectral index."
    elif not is_known.any():
        why_unknown = (
            "The channels lie too close together for a spectral index: they cover "
            f"{part_text(np.ptp(x))} of the reference frequency, and the error of the "
            f"index is at least {number_text(np.nanmin(error), 2)}."
        )
    return SpectralIndex(
        np.where(is_known, value, np.nan),
        np.where(is_known, error, np.nan),
        why_unknown,
        corrected or not is_mfs or has_polynomial,
    )


def true_spectral_index(terms, noise, corrected, pixels):
    """The spectral index of the known sky, made of its Taylor terms as that of the image
    (:func:`spectral_index`, which takes the same parameters).

    Parameters
    ----------
    terms, noise, corrected, pixels
        As for :func:`spectral_index`.
    """
    from astroviper.processing_functions.image_analysis.taylor_terms import (
        spectral_index_of_terms,
    )

    if noise.channels.normalization is not None:
        from astroviper.processing_functions.imaging.normalization.taylor_terms_of_sky import (
            known_sky_index,
        )

        ll, mm = np.broadcast_arrays(
            noise.images.l.values[:, None], noise.images.m.values
        )
        return known_sky_index(
            np.asarray(terms).reshape(len(terms), -1),
            noise.channels.normalization,
            ll[pixels].ravel(),
            mm[pixels].ravel(),
        ).reshape(terms[0].shape)
    return spectral_index_of_terms(
        _terms_of_the_sky(terms, noise, corrected, pixels),
        noise.channels.x[noise.channels.has_weight],
    )


def _terms_of_the_sky(terms, noise, corrected, pixels):
    """Taylor terms without the primary beam. The terms of an MFS image that is not
    corrected for it are divided by its polynomial, as the restore divides them; those of
    an MVC image have one primary beam, which leaves their ratio as it is."""
    beam = noise.beam_polynomial()
    if corrected or beam is None:
        return terms
    import xarray as xr

    from astroviper.processing_functions.imaging.imaging_conclude.restore import (
        divide_taylor_polynomials,
    )

    def stack(planes):
        planes = np.asarray(planes, dtype=np.float64)
        return xr.DataArray(planes.reshape(1, len(planes), 1, -1, 1), dims=_AXES)

    of_beam = [plane[pixels] for plane in beam[: len(terms)]]
    divided = divide_taylor_polynomials(
        stack(terms), stack(of_beam), noise.primary_beam_limit
    )
    return divided.values.reshape(np.shape(terms))
