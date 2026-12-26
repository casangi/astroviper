"""The images of a run as the sections of its report take them.

The sections of the imaging reports take the images as one dataset with the dimensions
``(time, frequency, polarization, l, m)``, or with ``taylor_term`` in the place of
``frequency``, and the names of the variables of a cube's image store (``SKY_RESTORED``,
``PRIMARY_BEAM``, ``BEAM_FIT_PARAMS_SKY_RESTORED``, ...). A variable without this axis is
the same for all channels. The dataset may be opened lazily: the planes of one channel are
in memory at a time. The sections do not know the application, which opens its images.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

# The restored images in the order in which they are taken, and what they are.
RESTORED_IMAGES = {
    "SKY_RESTORED_PRIMARY_BEAM_CORRECTED": "corrected for the primary beam",
    "SKY_RESTORED": "not corrected for the primary beam",
}
BEAMS = (
    "BEAM_FIT_PARAMS_SKY_RESTORED",
    "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION",
)
# The least brightness of a source as a multiple of the noise, and the most sources that
# are listed.
SOURCE_TIMES_NOISE = 10.0
MAX_SOURCES = 8
# The model of a plane is said to lie elsewhere than in the sources if it holds more flux
# than so many times the noise, and less than this part of it lies in them.
_MODEL_TIMES_NOISE = 10.0
_PART_IN_SOURCES = 0.5
# Of more ranges of channels than this a text tells only where they start and end.
_MAX_RANGES = 6
# The planes that were read last are kept for the next section, up to so many bytes.
_KEPT_BYTES = 250_000_000
# The two axes that an image may have, and what a place on them is called.
_AXES = {"frequency": "channel", "taylor_term": "Taylor term"}


def sentence(text):
    """``text`` with a capital letter at its start."""
    return text[:1].upper() + text[1:]


def channel_text(channel, frequency):
    """``"channel 3 (of 0 to 11), 3.05 GHz"``, or ``"3.05 GHz"`` for the only one.

    Parameters
    ----------
    channel : int
        From 0 on, as in the image.
    frequency : array_like, [n_frequency]
        Of the channels in Hz.
    """
    place = f"{frequency[channel] / 1e9:.6g} GHz"
    if len(frequency) == 1:
        return place
    return f"channel {channel} (of 0 to {len(frequency) - 1}), {place}"


def and_text(words):
    """``"a, b and c"`` for a list of texts."""
    *first, last = words
    return f"{', '.join(first)} and {last}" if first else last


def _runs(numbers):
    """The runs of neighbours among sorted whole numbers."""
    numbers = np.asarray(numbers)
    return np.split(numbers, np.flatnonzero(np.diff(numbers) > 1) + 1)


def span_text(first, last):
    """``"3 to 7"``, or ``"3"`` if both are the same."""
    return f"{first}" if f"{first}" == f"{last}" else f"{first} to {last}"


def ranges_text(numbers):
    """``"0 to 40, 77, 160 to 199"`` for sorted whole numbers."""
    return ", ".join(span_text(run[0], run[-1]) for run in _runs(numbers))


def channels_text(channels, frequency):
    """``"channel 7 (3.07 GHz)"`` or ``"channels 0 to 2 (3 to 3.02 GHz), 7 (3.07 GHz)"``.

    Parameters
    ----------
    channels : list of int
        Sorted.
    frequency : array_like, [n_frequency]
        Of all channels in Hz.
    """

    def with_frequency(first, last):
        places = (f"{frequency[channel] / 1e9:.6g}" for channel in (first, last))
        return f"{span_text(first, last)} ({span_text(*places)} GHz)"

    runs = _runs(channels)
    if len(runs) > _MAX_RANGES:
        ends = with_frequency(channels[0], channels[-1])
        return f"{len(runs)} ranges of channels from {ends}"
    name = "channel" if len(channels) == 1 else "channels"
    return f"{name} {', '.join(with_frequency(run[0], run[-1]) for run in runs)}"


def rms(values):
    """The rms of the finite values, NaN without any."""
    values = np.atleast_1d(np.asarray(values, dtype=np.float64))
    values = values[np.isfinite(values)]
    return float(np.sqrt(np.mean(values**2))) if values.size else np.nan


def plane_name(label):
    """``"Stokes Q"``, or the label if it is not that of a Stokes plane."""
    return f"Stokes {label}" if label in ("I", "Q", "U", "V") else str(label)


def channel_with_the_most(flux):
    """The channel with the largest value; of channels with nearly the same value that in
    the middle, and the middle channel if no value is finite."""
    flux = np.asarray(flux, dtype=np.float64)
    finite = np.isfinite(flux)
    if not finite.any():
        return len(flux) // 2
    largest = flux[finite].max()
    most = np.flatnonzero(finite & (flux >= largest - 1e-3 * abs(largest)))
    return int(most[len(most) // 2])


class ModelInSources(NamedTuple):
    """The flux of the model of a plane in Jy (the sum of the absolute values), the part of
    it that lies in sources of the restored image, and the noise of the plane in
    Jy/beam."""

    flux: float
    part: float
    noise: float

    @property
    def is_elsewhere(self):
        """Whether much of the flux lies in no source."""
        return (
            self.flux > _MODEL_TIMES_NOISE * self.noise and self.part < _PART_IN_SOURCES
        )


class RunImages:
    """The images of a run at its first time, with their beams and their noise.

    Parameters
    ----------
    img_xds : xarray.Dataset
        The images; see the text of the module.
    primary_beam_limit : float
        The level of the primary beam down to which the run images the sky.
    noise : xarray.DataArray, optional
        Noise of the residual in Jy/beam with the dimensions ``(time, frequency,
        polarization)``.
    noise_model : TaylorNoise, optional
        For an image whose noise is not that of the residual divided by the primary beam
        (:class:`~astroviper.distributed_applications.imaging.reports_generation.taylor_images.TaylorNoise`).

    Attributes
    ----------
    img_xds : xarray.Dataset
    images : xarray.Dataset
        The images at the first time.
    stokes : list of str
    axis : str
        ``"frequency"`` or ``"taylor_term"``. What the sections call a channel is a place
        on this axis.
    axis_name : str
        ``"channel"`` or ``"Taylor term"``.
    frequency : numpy.ndarray, [n_frequency]
        Hz; the reference frequency for Taylor terms.
    l, m : numpy.ndarray
        Coordinates of the pixels in radians.
    cell_size : float
        In radians.
    restored : str
        Name of the restored image: the one that is corrected for the primary beam, if the
        run kept it.
    corrected : bool
        Whether it is corrected for the primary beam.
    beams : str or None
        Name of the restoring beams, or of the fits of the point spread function if these
        are not there.
    regions : dict
        ``{channel: region}``, the regions with the brightest emission that were sought
        (:func:`~astroviper.distributed_applications.imaging.reports_generation.imaging_report.emission_region`).
    spectral_index : SpectralIndex or None
        That of a continuum image
        (:class:`~astroviper.distributed_applications.imaging.reports_generation.taylor_images.SpectralIndex`),
        which its report sets.
    data_frequency : numpy.ndarray, [n_channels_of_the_data], or None
        Hz; the channels that the Taylor terms of a continuum image come from, which its
        report sets.
    phase_centers : PhaseCenters or None
        Those of a mosaic
        (:class:`~astroviper.distributed_applications.imaging.reports_generation.mosaic_report.PhaseCenters`),
        which its report sets.
    primary_beam_text : str
        What the primary beam of a continuum image is, which its report sets.
    no_residual_text : str
        Why the residual that a run kept is left out, a sentence.
    """

    def __init__(self, img_xds, *, primary_beam_limit, noise=None, noise_model=None):
        self.img_xds = img_xds
        self.images = img_xds.isel(time=0)
        self.primary_beam_limit = primary_beam_limit
        self.noise = noise
        self.noise_model = noise_model
        self.stokes = [str(label) for label in img_xds["polarization"].values]
        self.axis = "frequency" if "frequency" in img_xds.dims else "taylor_term"
        self.axis_name = _AXES[self.axis]
        self.n_channels = img_xds.sizes[self.axis]
        if "frequency" in img_xds.coords:
            self.frequency = np.atleast_1d(
                np.asarray(img_xds["frequency"].values, dtype=np.float64)
            )
        self.l, self.m = img_xds["l"].values, img_xds["m"].values
        self.cell_size = abs(float(self.l[1] - self.l[0]))
        self.restored = next(
            (name for name in RESTORED_IMAGES if name in img_xds), "SKY_RESTORED"
        )
        self.corrected = self.restored.endswith("CORRECTED")
        self.beams = next((name for name in BEAMS if name in img_xds), None)
        self.regions = {}
        self.spectral_index = None
        self.data_frequency = None
        self.phase_centers = None
        self.primary_beam_text = ""
        self.no_residual_text = ""
        # {(name, channel): planes}, those that were asked for last at the end.
        self._kept = {}
        # {channel: what model_in_sources found}
        self._models = {}

    @property
    def restored_name(self):
        """What the restored image is, in words; ``""`` if the run did not keep it."""
        if self.restored not in self.images:
            return ""
        return f"The restored image is {RESTORED_IMAGES[self.restored]}"

    @property
    def first_plane(self):
        """The number of the plane of Stokes I, 0 without it."""
        return self.stokes.index("I") if "I" in self.stokes else 0

    @property
    def kind_of_plane(self):
        """``"Stokes plane"``, or ``"polarization"`` if a plane is a correlation."""
        is_stokes = all(label in "IQUV" for label in self.stokes)
        return "Stokes plane" if is_stokes else "polarization"

    @property
    def centre(self):
        """The direction of ``l = m = 0`` in radians and its frame, as
        :func:`~astroviper.processing_functions.visibility_prediction.image_point_sources.image_reference_direction`
        gives them; None for an image without them or in another projection than SIN."""
        from astroviper.processing_functions.visibility_prediction.image_point_sources import (
            image_reference_direction,
        )

        try:
            return image_reference_direction(self.images)
        except ValueError:
            return None

    @property
    def channels_without_data(self):
        """The channels whose residual has no noise in any plane, as without a valid
        visibility, or that no task wrote; ``[]`` if the noise is not known."""
        if self.noise is None or self.axis != "frequency":
            return []
        noise = self.noise.isel(time=0).transpose("frequency", "polarization").values
        return np.flatnonzero(~(noise > 0).any(axis=1)).tolist()

    def channel_text(self, channel):
        """The place of a channel in words (:func:`channel_text`), or of a Taylor term."""
        if self.axis == "frequency":
            return channel_text(channel, self.frequency)
        place = f"reference frequency {self.frequency[0] / 1e9:.6g} GHz"
        if self.n_channels == 1:
            return place
        return f"Taylor term {channel} (of 0 to {self.n_channels - 1}), {place}"

    def ending(self, channel):
        """``"_channel_3"``, the end of the name of a figure of one channel, or
        ``"_taylor_term_1"``; ``""`` for the only channel."""
        name = self.axis_name.lower().replace(" ", "_")
        return f"_{name}_{channel}" if self.n_channels > 1 else ""

    def in_channel(self, channel):
        """``" in channel 3 (of 0 to 11), 3.05 GHz"`` or ``" at 3.05 GHz"``, to follow a
        value or a name."""
        if self.n_channels > 1:
            return f" in {self.channel_text(channel)}"
        article = "the " if self.axis == "taylor_term" else ""
        return f" at {article}{self.channel_text(channel)}"

    def is_signed(self, channel, stokes):
        """Whether an image can hold sources below 0: all but the total intensity, and all
        Taylor terms but the first one."""
        if self.axis == "taylor_term" and channel > 0:
            return True
        return stokes not in ("I", "XX", "YY", "RR", "LL")

    def planes(self, name, channel, stokes=None):
        """The planes ``(polarization, l, m)`` of an image in one channel, in memory, for
        reading only: the last ones are kept for the next section that takes them."""
        planes = self._kept.pop((name, channel), None)
        if planes is None:
            planes = self.images[name].isel({self.axis: channel}, missing_dims="ignore")
            planes = planes.transpose(..., "l", "m").load()
        self._kept[name, channel] = planes
        while (
            len(self._kept) > 1
            and sum(kept.nbytes for kept in self._kept.values()) > _KEPT_BYTES
        ):
            del self._kept[next(iter(self._kept))]
        return planes if stokes is None else planes.sel(polarization=stokes)

    def beam(self, channel):
        """The restoring beam of a channel, ``[major, minor, position angle]`` in rad."""
        beams = self.images[self.beams].isel(polarization=0)
        beams = beams.isel({self.axis: channel}, missing_dims="ignore")
        return np.asarray(beams.values, dtype=np.float64)

    def beam_width(self, channel):
        """The mean full width at half maximum of the restoring beam in radians."""
        return float(np.sqrt(np.prod(self.beam(channel)[:2])))

    def beams_in_a_pixel(self, channel):
        """The area of a pixel divided by that of the restoring beam."""
        area = np.pi / (4.0 * np.log(2.0)) * self.beam_width(channel) ** 2
        return self.cell_size**2 / area

    def flux(self, planes, channel):
        """The sum of images in Jy/beam as a flux in Jy, for each plane."""
        flux = planes.sum(("l", "m"), dtype=np.float64)
        return flux * self.beams_in_a_pixel(channel)

    def noise_of_residual(self, channel, stokes):
        """The noise of the residual image in Jy/beam, the rms over the planes ``stokes``;
        NaN if it is not known."""
        if self.noise is None:
            return np.nan
        noise = self.noise.isel({"time": 0, self.axis: channel})
        return rms(noise.sel(polarization=stokes))

    def noise_of(self, channel, stokes):
        """The noise of the restored image in Jy/beam, at the pixels of the image.

        Parameters
        ----------
        channel : int
        stokes : list of str
            The rms of the noise of these planes is given.

        Returns
        -------
        float or xarray.DataArray
            A number, or a plane for an image corrected for the primary beam; NaN if the
            noise is not known.
        """
        import xarray as xr

        if self.noise_model is not None:
            variance = self.noise_model.covariance(
                channel, channel, stokes, self.corrected
            )
            noise = np.sqrt(variance)
            if np.ndim(noise) == 0:
                return float(noise)
            pixels = {"l": self.l, "m": self.m}
            return xr.DataArray(noise, dims=("l", "m"), coords=pixels)
        noise = self.noise_of_residual(channel, stokes)
        if np.isfinite(noise) and self.corrected and "PRIMARY_BEAM" in self.images:
            return noise / self.primary_beam(channel)
        return noise

    def noise_on_the_sky(self, channel, stokes, places):
        """The noise in Jy/beam of the brightness that is corrected for the primary beam,
        for one Stokes plane at the pixels ``places [n, 2]``."""
        pixels = tuple(np.asarray(places).T)
        if self.noise_model is not None:
            variance = self.noise_model.covariance(channel, channel, [stokes], True)
            shape = (len(self.l), len(self.m))
            return np.sqrt(np.broadcast_to(variance, shape)[pixels])
        noise = np.full(len(places), self.noise_of_residual(channel, [stokes]))
        if "PRIMARY_BEAM" in self.images:
            noise = noise / self.primary_beam(channel).values[pixels]
        return noise

    def primary_beam(self, channel):
        """The primary beam of a channel where it is not below the limit, else NaN."""
        level = self.planes("PRIMARY_BEAM", channel).isel(polarization=0, drop=True)
        return level.where(level >= self.primary_beam_limit)

    def apparent(self, channel, stokes=None):
        """The restored planes that are not corrected for the primary beam, whose noise is
        the same at all places."""
        if "SKY_RESTORED" in self.images:
            return self.planes("SKY_RESTORED", channel, stokes)
        planes = self.planes(self.restored, channel, stokes)
        if not self.corrected or "PRIMARY_BEAM" not in self.images:
            return planes
        return planes * self.primary_beam(channel)

    def model_in_sources(self, channel):
        """What part of the model of a channel lies in sources above 5 times the noise
        (:func:`~astroviper.processing_functions.image_analysis.bright_sources.model_flux_in_sources`).

        Returns
        -------
        dict
            ``{Stokes: ModelInSources}``, empty if the run did not keep what this needs.
        """
        if channel not in self._models:
            self._models[channel] = self._model_in_sources(channel)
        return self._models[channel]

    def _model_in_sources(self, channel):
        import xarray as xr

        from astroviper.processing_functions.image_analysis.bright_sources import (
            model_flux_in_sources,
        )

        if (
            not {self.restored, "SKY_MODEL"} <= set(self.images)
            or self.beams is None
            or self.noise is None
            or not np.isfinite(self.beam_width(channel))
        ):
            return {}
        noise = xr.DataArray(
            [self.noise_of_residual(channel, [label]) for label in self.stokes],
            dims="polarization",
        )
        found = model_flux_in_sources(
            self.planes("SKY_MODEL", channel).drop_vars("polarization"),
            self.apparent(channel).drop_vars("polarization"),
            noise,
            self.beam_width(channel) / self.cell_size,
        )
        return {
            label: ModelInSources(
                float(found["FLUX"][index]),
                float(found["PART_IN_SOURCES"][index]),
                float(noise[index]),
            )
            for index, label in enumerate(self.stokes)
        }


class Sources(NamedTuple):
    """The brightest sources of a channel, from the brightest one on.

    ``places`` holds the pixels ``(l, m)`` of their maxima, ``regions`` the number of the
    source of each pixel (0 outside of all sources), and ``image`` the name of the image
    in which they were found."""

    channel: int
    places: np.ndarray
    regions: np.ndarray
    image: str


def find_sources(images, channel):
    """The sources of a channel that are brighter than :data:`SOURCE_TIMES_NOISE` times
    the noise (:func:`~astroviper.processing_functions.image_analysis.bright_sources.brightest_sources`),
    at most :data:`MAX_SOURCES`, or ``None`` without an image that shows the sky.

    They are sought in Stokes I of the image that is not corrected for the primary beam,
    where the primary beam is not below the limit; in the model without a restored image.
    Where the noise of the residual is not known, the robust rms of the image takes its
    place.
    """
    from astroviper.processing_functions.image_analysis.bright_sources import (
        brightest_sources,
    )
    from astroviper.processing_functions.image_analysis.statistics import (
        create_statistics_state,
        statistics_mad_sigma,
    )

    label = images.stokes[images.first_plane]
    if images.beams is None or not np.isfinite(images.beam_width(channel)):
        return None
    if images.restored in images.images:
        image, brightness = images.restored, images.apparent(channel, label)
        noise = images.noise_of_residual(channel, [label])
        if not np.isfinite(noise):
            state = create_statistics_state(
                brightness, ("l", "m"), statistics=("mad_sigma",)
            )
            noise = float(statistics_mad_sigma(state))
    elif "SKY_MODEL" in images.images:
        image, noise = "SKY_MODEL", np.nan
        brightness = images.planes(image, channel, label)
    else:
        return None
    if "PRIMARY_BEAM" in images.images:
        brightness = brightness.where(images.primary_beam(channel) > 0)
    width = images.beam_width(channel) / images.cell_size
    places, regions = brightest_sources(
        brightness.values,
        noise,
        width,
        MAX_SOURCES,
        peak_times_noise=SOURCE_TIMES_NOISE,
    )
    return Sources(channel, places, regions, image)
