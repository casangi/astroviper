"""The images of a run as the sections of its report take them.

The sections of the imaging reports take the images as one dataset with the dimensions
``(time, frequency, polarization, l, m)``, or with ``taylor_term`` in the place of
``frequency``, and the names of the variables of a cube's image store (``SKY_RESTORED``,
``PRIMARY_BEAM``, ``BEAM_FIT_PARAMS_SKY_RESTORED``, ...). A variable without this axis is
the same for all channels. The dataset may be opened lazily: the planes of one channel are
in memory at a time. The sections do not know the application, which opens its images.
"""

from __future__ import annotations

from functools import cached_property
from typing import NamedTuple

import numpy as np
from xarray.backends import BackendArray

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
# A sum over a source, or its value at a known place, is clear if it is above so many times
# its noise. What is found as the largest value of an image has a higher limit in an image of
# many beams (RunImages.limit_of_noise).
CLEAR_TIMES_NOISE = 5.0
# A residual that is above the limit of the noise by less than this can still be a rare peak
# of the noise: with this distance the chance is not 1 % but about 0.05 %.
LIKE_NOISE = 0.5
# A measured noise that is more than so many times that of the weights holds emission or
# sidelobes that are left in the residual. Where it is smaller by this factor, the
# deconvolution cleaned noise.
_TIMES_NOISE_OF_WEIGHTS = 1.3
# Simulated data whose measured noise is in all planes less than this part of that of the
# weights have no noise: a deconvolution that cleans noise makes the residual about 0.5 times
# as small, not 0.3 times.
_WITHOUT_NOISE = 0.3
# The model of a plane is said to lie elsewhere than in the sources if it holds more flux
# than so many times the noise, and less than this part of it lies in them.
_MODEL_TIMES_NOISE = 10.0
_PART_IN_SOURCES = 0.5
# A source is called extended if its flux is more than so many times that of a source like
# the beam with the same peak.
TIMES_FLUX_OF_BEAM = 1.5
# The beams of the channels are called the same if no axis differs by more than this part.
_SAME_BEAM = 0.01
# Of more ranges of channels than this a text tells only where they start and end.
_MAX_RANGES = 6
# At most so many of the listed point sources have a ring in an image, the brightest ones.
_MAX_RINGS = 100
# The planes that were read last are kept for the next section, up to so many bytes.
_KEPT_BYTES = 250_000_000
# A chunk of a file that holds several channels is read whole. Those of them that follow the
# wanted one are kept with it, up to this part of the bytes: with three images of a run and
# the known sky all are kept that a section takes at once.
_PART_FOR_AN_IMAGE = 0.25
# The two axes that an image may have, and what a place on them is called.
_AXES = {"frequency": "channel", "taylor_term": "Taylor term"}


def can_be_kept(planes):
    """Whether the planes of one channel of an image are so small that
    :class:`RunImages` keeps them for the next section.

    Parameters
    ----------
    planes : xarray.DataArray or xarray.Dataset
        Of one image, lazily opened.
    """
    return planes.nbytes <= _PART_FOR_AN_IMAGE * _KEPT_BYTES


def chunks_along(image, axis):
    """The parts of an axis of a lazily opened image as slices, each with one chunk of its
    file, or with one index of an image in memory: who takes one after the other reads each
    chunk once, and holds one at a time.

    Parameters
    ----------
    image : xarray.DataArray
    axis : str

    Returns
    -------
    list of slice
    """
    # Of the image alone: its coordinates may have other chunks.
    sizes = image.variable.chunksizes.get(axis, [1] * image.sizes[axis])
    ends = np.cumsum(sizes).tolist()
    return [slice(end - size, end) for end, size in zip(ends, sizes, strict=True)]


def _chunk_with(image, axis, index):
    """The one of the :func:`chunks_along` an ``axis`` with an ``index``."""
    return next(part for part in chunks_along(image, axis) if index < part.stop)


def open_fits_image(path, key, kept_beams):
    """The image of a FITS file of a run, lazily opened, and the beams in this file.

    Parameters
    ----------
    path : str
    key : str
        That of the image in the file, as ``"sky_restored"``.
    kept_beams : list of str
        The keys of the beams that the run kept, as
        ``"beam_fit_params_point_spread_function"``.

    Returns
    -------
    image : xarray.Dataset
        The image, ``(time, frequency, polarization, l, m)``, under its name in a Zarr store.
    beams : xarray.DataArray or None
        The beams, ``(time, frequency, polarization, beam_params_label)``, with the name of
        their variable in a Zarr store: a restored image holds those that it was restored
        with, the others the fits of the point spread function
        (:func:`~astroviper.utils.io.chunk_io.fits_blocks.beams_table_variable`). ``None``
        for a file without beams.
    """
    from xradio.image import open_image

    from astroviper.utils.io.chunk_io.fits_blocks import (
        RESTORED_VARIABLES,
        beams_table_variable,
    )

    image = open_image({key: path})
    name = key.upper()
    beams = image.get("BEAM_FIT_PARAMS_" + name)
    if key in RESTORED_VARIABLES:
        kind = "beam_fit_params_sky_restored"
    elif key == "point_spread_function":
        kind = "beam_fit_params_point_spread_function"
    else:
        kind = beams_table_variable(key, kept_beams)
    has_beams = beams is not None and kind is not None
    return image[[name]], beams.rename(kind.upper()) if has_beams else None


def sentence(text):
    """``text`` with a capital letter at its start.

    Parameters
    ----------
    text : str
    """
    return text[:1].upper() + text[1:]


def frequency_texts(values, frequency):
    """Frequencies in GHz as numbers with the digits that tell the channels apart.

    Parameters
    ----------
    values : array_like
        In Hz.
    frequency : array_like, [n_frequency]
        Of all channels in Hz.

    Returns
    -------
    list of str
    """
    places = np.unique(np.asarray(frequency, dtype=np.float64))
    digits = 6
    if places.size > 1:
        step = float(np.diff(places).min())
        digits = max(digits, int(np.ceil(np.log10(places[-1] / step))) + 1)
    return [f"{value / 1e9:.{digits}g}" for value in np.atleast_1d(values)]


def channel_text(channel, frequency):
    """``"channel 3 (of 0 to 11), 3.05 GHz"``, or ``"3.05 GHz"`` for the only one.

    Parameters
    ----------
    channel : int
        From 0 on, as in the image.
    frequency : array_like, [n_frequency]
        Of the channels in Hz.
    """
    place = f"{frequency_texts(frequency[channel], frequency)[0]} GHz"
    if len(frequency) == 1:
        return place
    return f"channel {channel} (of 0 to {len(frequency) - 1}), {place}"


def times_noise_text(value):
    """``"92 × the noise"``, with spaces that keep it on one line.

    Parameters
    ----------
    value : float
    """
    from astroviper.distributed_applications.reports.figure_style import number_text

    words = [number_text(value, 2), "\N{MULTIPLICATION SIGN}", "the", "noise"]
    return "\N{NO-BREAK SPACE}".join(words)


def all_text(n, nouns):
    """``"all 200 channels"``, ``"both channels"``.

    Parameters
    ----------
    n : int
        At least 2.
    nouns : str
        The plural.
    """
    return f"both {nouns}" if n == 2 else f"all {n} {nouns}"


def and_text(words):
    """``"a, b and c"`` for a list of texts.

    Parameters
    ----------
    words : list of str
        At least one.
    """
    *first, last = words
    return f"{', '.join(first)} and {last}" if first else last


def _runs(numbers):
    """The runs of neighbours among sorted whole numbers."""
    numbers = np.asarray(numbers)
    return np.split(numbers, np.flatnonzero(np.diff(numbers) > 1) + 1)


def span_text(first, last):
    """``"3 to 7"``, or ``"3"`` if both are the same.

    Parameters
    ----------
    first, last : int or str
    """
    return f"{first}" if f"{first}" == f"{last}" else f"{first} to {last}"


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
        places = frequency_texts([frequency[first], frequency[last]], frequency)
        return f"{span_text(first, last)} ({span_text(*places)} GHz)"

    runs = _runs(channels)
    if len(runs) > _MAX_RANGES:
        ends = with_frequency(channels[0], channels[-1])
        return f"{len(runs)} ranges of channels from {ends}"
    name = "channel" if len(channels) == 1 else "channels"
    return f"{name} {', '.join(with_frequency(run[0], run[-1]) for run in runs)}"


def frequency_range_text(frequency):
    """``"8 channels from 1 to 2 GHz"`` for the frequencies of all channels in Hz.

    Parameters
    ----------
    frequency : array_like, [n_frequency]
    """
    if len(frequency) == 1:
        return f"one channel at {frequency_texts(frequency, frequency)[0]} GHz"
    first, last = frequency_texts([frequency[0], frequency[-1]], frequency)
    return f"{len(frequency)} channels from {first} to {last} GHz"


def rms(values):
    """The rms of the finite values, NaN without any.

    Parameters
    ----------
    values : array_like
    """
    values = np.atleast_1d(np.asarray(values, dtype=np.float64))
    values = values[np.isfinite(values)]
    return float(np.sqrt(np.mean(values**2))) if values.size else np.nan


def robust_rms(plane, pixels=None):
    """The robust rms of the finite pixels of a plane ``[n_l, n_m]``: 1.4826 times the
    median of the absolute deviations from the median, over the pixels that
    :func:`~astroviper.processing_functions.image_analysis.plane_statistics.calculate_plane_statistics`
    takes for it.

    Parameters
    ----------
    plane : array_like, [n_l, n_m]
    pixels : numpy.ndarray of bool, [n_l, n_m], optional
        Those that count, by default all
        (:meth:`RunImages.pixels_with_noise`).
    """
    import xarray as xr

    from astroviper.processing_functions.image_analysis.image_statistics import mad_step
    from astroviper.processing_functions.image_analysis.statistics import (
        create_statistics_state,
        statistics_mad_sigma,
    )

    plane = np.asarray(plane)
    step = mad_step(plane.size)
    sample = plane[::step, ::step]
    if pixels is not None:
        sample = np.where(pixels[::step, ::step], sample, np.nan)
    sample = xr.DataArray(sample, dims=("l", "m"))
    state = create_statistics_state(sample, ("l", "m"), statistics=("mad_sigma",))
    return float(statistics_mad_sigma(state))


def plane_name(label):
    """``"Stokes Q"``, or the label if it is not that of a Stokes plane.

    Parameters
    ----------
    label : str
    """
    return f"Stokes {label}" if label in ("I", "Q", "U", "V") else str(label)


def planes_text(labels):
    """``"Stokes Q, U and V"``, or ``"XX and YY"`` for planes that are correlations.

    Parameters
    ----------
    labels : list of str
    """
    is_stokes = all(label in ("I", "Q", "U", "V") for label in labels)
    return f"{'Stokes ' if is_stokes else ''}{and_text([str(x) for x in labels])}"


def _channel_with_the_largest(values):
    """The channel with the largest finite value; of channels with nearly the same value
    that in the middle."""
    largest = np.nanmax(values)
    # A comparison with NaN is false.
    most = np.flatnonzero(values >= largest - 1e-3 * abs(largest))
    return int(most[len(most) // 2])


class ModelInSources(NamedTuple):
    """The flux of the model of a plane in Jy.

    ``flux`` is the sum of the absolute values, the sky times the primary beam, ``part``
    the part of it that lies in sources of the restored image, ``noise`` the noise of the
    residual in Jy/beam, and ``on_the_sky`` the flux in the sources with its sign, divided
    by the primary beam."""

    flux: float
    part: float
    noise: float
    on_the_sky: float

    @property
    def elsewhere(self):
        """The sum of the absolute values that lies in no source."""
        return self.flux * (1.0 - np.nan_to_num(self.part))

    @property
    def is_elsewhere(self):
        """Whether much of the flux lies in no source."""
        return (
            self.flux > _MODEL_TIMES_NOISE * self.noise and self.part < _PART_IN_SOURCES
        )


class LeftInResidual(NamedTuple):
    """The flux of the sources of a channel that the deconvolution left in the residual.

    ``left``, ``flux`` and ``noise`` have the shape ``[n_source, n_stokes]``: the flux in
    the residual, that in the restored image, and the noise of both, in Jy on the sky."""

    left: np.ndarray
    flux: np.ndarray
    noise: np.ndarray

    def of_planes(self):
        """The flux of each plane that is left, that of the plane and the noise of both,
        ``[3, n_stokes]``: sums over the sources in which the plane is brighter than
        :data:`CLEAR_TIMES_NOISE` times the noise, NaN without one. What has the other sign
        than its source counts below 0: there the model holds too much."""
        is_clear = np.abs(self.flux) > CLEAR_TIMES_NOISE * self.noise
        sums = np.stack(
            [
                np.sum(self.left * np.sign(self.flux), axis=0, where=is_clear),
                np.sum(np.abs(self.flux), axis=0, where=is_clear),
                np.sqrt(np.sum(self.noise**2, axis=0, where=is_clear)),
            ]
        )
        return np.where(is_clear.any(axis=0), sums, np.nan)


class LargestResidual(NamedTuple):
    """The pixel of the residual of a run that is the largest multiple of the noise.

    ``brightness`` is its value in Jy/beam with its sign, and ``pixel`` its place ``(l,
    m)``. ``limit`` is the multiple of the noise above which a residual is no peak of the
    noise (:meth:`RunImages.limit_of_noise`); ``n_planes`` tells how many planes have a
    residual above it."""

    times_noise: float
    brightness: float
    channel: int
    stokes: str
    pixel: tuple
    limit: float
    n_planes: int


class _ModelWithList(BackendArray):
    """The sky model of a run ``(frequency, polarization, l, m)`` with the point sources that
    it lists beside its pixels: a part that is read has their flux, times the primary beam,
    in the pixels nearest to them.

    Parameters
    ----------
    img_xds : xarray.Dataset
        The images of the run with the primary beam.
    """

    def __init__(self, img_xds):
        self.dims = ("frequency", "polarization", "l", "m")
        self._img_xds = img_xds
        self._model, self._primary_beam = (
            img_xds[name].isel(time=0).transpose(*self.dims)
            for name in ("SKY_MODEL", "PRIMARY_BEAM")
        )
        self.shape, self.dtype = self._model.shape, self._model.dtype
        self._is_in_memory = not self._model.chunks
        # {channel: what _in_pixels found}
        self._listed = {}

    def __getitem__(self, key):
        from xarray.core import indexing

        return indexing.explicit_indexing_adapter(
            key, self.shape, indexing.IndexingSupport.BASIC, self._read
        )

    def _read(self, key):
        """The part of the model at a whole number or a slice for each dimension."""
        # In the thread that reads the image, which can be one of dask.
        part = self._model[key].compute(scheduler="synchronous").values
        if self._is_in_memory or not part.flags.writeable:
            part = part.copy()
        channels, planes, rows, columns = (
            np.atleast_1d(np.arange(size)[of_axis])
            for size, of_axis in zip(self.shape, key, strict=True)
        )
        of_channels = part.reshape(*map(len, (channels, planes, rows, columns)))
        for in_channel, channel in zip(of_channels, channels.tolist(), strict=True):
            for (row, column), flux in zip(*self._in_pixels(channel), strict=True):
                pixel = np.ix_(np.arange(len(planes)), rows == row, columns == column)
                in_channel[pixel] += flux[planes, None, None]
        return part

    def _in_pixels(self, channel):
        """The pixels ``(l, m)`` nearest to the listed sources of a channel, and the flux of
        each source there times the primary beam, ``[n_source, n_stokes]``."""
        import xarray as xr

        from astroviper.processing_functions.image_analysis.known_sky_comparison import (
            known_point_sources,
        )

        if channel not in self._listed:
            flux, _, pixels = known_point_sources(
                self._img_xds, (0, channel), "model", self._img_xds
            )
            if len(pixels):
                rows, columns = (xr.DataArray(axis, dims="source") for axis in pixels.T)
                level = self._primary_beam.isel(frequency=channel, l=rows, m=columns)
                level = level.compute(scheduler="synchronous").values
                flux = flux * np.nan_to_num(level)
            self._listed[channel] = pixels, flux.T
        return self._listed[channel]


def _model_with_list(img_xds):
    """The :class:`_ModelWithList` as an ``xarray.Variable`` with the chunks of the model."""
    import uuid

    import xarray as xr
    from xarray.core import indexing

    image = _ModelWithList(img_xds)
    model = xr.Variable(image.dims, indexing.LazilyIndexedArray(image))
    # Those of the variable: a coordinate can have other ones.
    chunks = img_xds["SKY_MODEL"].variable.isel(time=0).chunksizes
    # Dask would make a name from the values of the image.
    name = f"model_with_list_{uuid.uuid4().hex}"
    return model.chunk(chunks, name=name) if chunks else model


class RunImages:
    """The images of a run at its first time, with their beams and their noise.

    It is a class, and the comparisons with a known sky are classes of its kind, because
    the opened image stores and what was read from them belong together: all sections of a
    report take the same planes, noises and regions, and each is read or found once.

    Parameters
    ----------
    img_xds : xarray.Dataset
        The images; see the text of the module.
    primary_beam_limit : float
        The level of the primary beam down to which an image is corrected for it, compared
        and searched for sources.
    noise : xarray.DataArray, optional
        Noise of the residual in Jy/beam with the dimensions ``(time, frequency,
        polarization)``.
    restored_noise : RestoredNoise, optional
        Of a run that got a ``restoring_beam``: the noise of its restored image
        (:class:`~astroviper.distributed_applications.imaging.reports_generation.restored_noise.RestoredNoise`).
        Without it this is the noise of the residual.
    noise_model : TaylorNoise, optional
        For an image whose noise is not that of the residual divided by the primary beam
        (:class:`~astroviper.distributed_applications.imaging.reports_generation.taylor_images.TaylorNoise`).
    noise_of_weights : xarray.DataArray, optional
        The noise that the weights of the visibilities give the residual, as ``noise``.
    noise_ends : bool, optional
        Whether the images have noise only where the primary beam is not below its limit, as
        those of a run with beam models of the antennas: beyond, they go to 0. By default
        they have the same noise at all pixels.

    Attributes
    ----------
    img_xds : xarray.Dataset
    images : xarray.Dataset
        The images at the first time. ``SKY_MODEL`` of a run that lists point sources beside
        the pixels of its sky model has them, too, in the pixels nearest to them, if the run
        kept the primary beam. That of ``img_xds`` has only the pixels.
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
    data_has_weight : numpy.ndarray of bool, [n_channels_of_the_data], or None
        Which of these channels have a visibility with a weight.
    phase_centers : PhaseCenters or None
        Those of a mosaic
        (:class:`~astroviper.distributed_applications.imaging.reports_generation.mosaic_report.PhaseCenters`),
        which its report sets.
    primary_beam_text : str
        What the primary beam of a continuum image is, which its report sets.
    is_simulated : bool
        Whether the data come from a simulation, whose weights are right: the report sets it
        if it has the true sky.
    no_residual_text : str
        Why the residual that a run kept is left out, a sentence.
    pixels_of_noise : str
        Which pixels the ``noise`` is that of, to follow it in a text: ``"where the primary
        beam is at least 0.05"``; ``""`` for all of them. The report sets it.
    """

    def __init__(
        self,
        img_xds,
        *,
        primary_beam_limit,
        noise=None,
        restored_noise=None,
        noise_model=None,
        noise_of_weights=None,
        noise_ends=False,
    ):
        self.img_xds = img_xds
        self.images = img_xds.isel(time=0)
        self.primary_beam_limit = primary_beam_limit
        self.noise_ends = noise_ends and "PRIMARY_BEAM" in img_xds
        self.pixels_of_noise = ""
        self.noise = noise
        self.restored_noise = restored_noise
        self.noise_model = noise_model
        self.noise_of_weights = noise_of_weights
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
        self.data_frequency = self.data_has_weight = None
        self.phase_centers = None
        self.primary_beam_text = ""
        self.no_residual_text = ""
        self.is_simulated = False
        # {(name, channel): planes}, those that were asked for last at the end.
        self._kept = {}
        # {channel: plane}, those of the last channel
        self._primary_beam, self._relative_noise = {}, {}
        # {channel: what model_in_sources found}
        self._models = {}
        # {channel: the listed point sources of the sky model}
        self._listed = {}
        if self.has_list_in_model:
            self.images = self.images.assign(SKY_MODEL=_model_with_list(img_xds))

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
    def first_is_signed(self):
        """Whether the first plane can hold sources below 0, as Stokes Q of an image
        without Stokes I."""
        return self.is_signed(0, self.stokes[self.first_plane])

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

    @property
    def max_listed_sources(self):
        """The length of the list of point sources that the sky model of each channel has
        beside its pixels (``max_point_sources``,
        :mod:`~astroviper.processing_functions.visibility_prediction.point_source_list`); 0
        for a run without a list."""
        return self.img_xds.sizes.get("point_source", 0)

    @property
    def has_list_in_model(self):
        """Whether the ``SKY_MODEL`` of the :attr:`images` has the listed point sources: not
        without the primary beam, which their flux needs."""
        needed = {"SKY_MODEL", "PRIMARY_BEAM"}
        return self.max_listed_sources > 0 and needed <= set(self.img_xds)

    @cached_property
    def _flux_of_the_lists(self):
        """The flux of the listed sources ``[n_channels, n_source, n_stokes]`` in Jy on the
        sky, NaN after the end of a list."""
        name = self.img_xds.attrs["data_groups"]["model"]["point_source_flux"]
        flux = self.img_xds[name].isel(time=0)
        return flux.transpose(self.axis, "point_source", "polarization").values

    @property
    def n_listed_sources(self):
        """The number of the point sources in the list of each channel, ``[n_channels]``."""
        return np.isfinite(self._flux_of_the_lists).any(axis=2).sum(axis=1)

    @property
    def flux_of_listed_sources(self):
        """The flux of the first plane in the list of each channel in Jy on the sky,
        ``[n_channels]``."""
        return np.nansum(self._flux_of_the_lists[..., self.first_plane], axis=1)

    def listed_sources(self, channel):
        """The point sources that the sky model of a channel lists beside its pixels, the
        brightest one first, as
        :class:`~astroviper.processing_functions.image_analysis.known_sky_comparison.KnownPointSources`
        with their flux on the sky; ``None`` for a run without a list.

        Parameters
        ----------
        channel : int
        """
        from astroviper.processing_functions.image_analysis.known_sky_comparison import (
            known_point_sources,
        )

        if not self.max_listed_sources:
            return None
        if channel not in self._listed:
            self._listed[channel] = known_point_sources(
                self.img_xds, (0, channel), "model", self.img_xds
            )
        return self._listed[channel]

    def rings(self, channel, stokes=None):
        """The entries of a panel with a ring at each listed point source of a channel
        (:func:`~astroviper.distributed_applications.reports.report_plots.plot_sky_images`),
        a ``dict``; empty without any.

        Parameters
        ----------
        channel : int
        stokes : str, optional
            Only those with a flux in this plane.
        """
        sources = self.listed_sources(channel)
        if sources is None:
            return {}
        flux = (
            sources.flux
            if stokes is None
            else sources.flux[[self.stokes.index(stokes)]]
        )
        places = sources.places[(flux != 0).any(axis=0)]
        which = "the"
        if len(places) > _MAX_RINGS:
            which = f"the {_MAX_RINGS} brightest of the {len(places)}"
        name = f"{which} point sources that the sky model lists beside its pixels"
        places = places[:_MAX_RINGS]
        return {"rings": places, "name_of_rings": name} if len(places) else {}

    @property
    def text_on_empty_channels(self):
        """A sentence for the figures over the channels, whose lines have a gap in the
        :attr:`channels_without_data`; ``""`` without any."""
        empty = self.channels_without_data
        if not empty:
            return ""
        text = self.channels_text(empty)
        has = "has" if len(empty) == 1 else "have"
        return f"{text[0].upper()}{text[1:]} {has} no data."

    @property
    def frequency_with_data(self):
        """The channels in Hz that the Taylor terms come from: those of the data that have
        a weight."""
        if self.data_has_weight is None or not self.data_has_weight.any():
            return self.data_frequency
        return self.data_frequency[self.data_has_weight]

    def without_empty_channels(self, values, axis=0):
        """A copy of ``values`` in which those of the :attr:`channels_without_data` are
        NaN; ``axis`` is that of the channels.

        Parameters
        ----------
        values : array_like
        axis : int, optional
        """
        values = np.array(values, dtype=np.float64)
        values[(slice(None),) * axis + (self.channels_without_data,)] = np.nan
        return values

    def channel_with_the_most(self, flux):
        """The channel with the most flux; of channels with nearly the same flux that in
        the middle.

        Parameters
        ----------
        flux : array_like, [n_channels]
            Of the first plane. Its sign does not count if this plane can be negative
            (:attr:`first_is_signed`).

        Returns
        -------
        int
            Never one of the :attr:`channels_without_data`, if there are others; the one in
            the middle without a flux.
        """
        flux = self.without_empty_channels(flux)
        if self.first_is_signed:
            flux = np.abs(flux)
        if np.nanmax(flux, initial=0.0) > 0.0:
            return _channel_with_the_largest(flux)
        empty = self.channels_without_data
        channels = [k for k in range(self.n_channels) if k not in empty]
        return channels[len(channels) // 2] if channels else self.n_channels // 2

    def channels_text(self, channels):
        """Some channels in words (:func:`channels_text`), or some Taylor terms: ``"Taylor
        terms 0 and 1"``.

        Parameters
        ----------
        channels : list of int
            Sorted.
        """
        if self.axis == "frequency":
            return channels_text(channels, self.frequency)
        name = f"{self.axis_name}s" if len(channels) > 1 else self.axis_name
        return f"{name} {and_text([str(channel) for channel in channels])}"

    def in_channels(self, channels):
        """``" in all 200 channels"`` or ``" in channels 3 to 7 (3.05 to 3.07 GHz)"``, to
        follow what is true for some channels; ``""`` for the only one.

        Parameters
        ----------
        channels : list of int
            Sorted.
        """
        if self.n_channels == 1:
            return ""
        if len(channels) == self.n_channels:
            return f" in {all_text(self.n_channels, f'{self.axis_name}s')}"
        return f" in {self.channels_text(channels)}"

    def channel_text(self, channel):
        """The place of a channel in words (:func:`channel_text`), or of a Taylor term.

        Parameters
        ----------
        channel : int
        """
        if self.axis == "frequency":
            return channel_text(channel, self.frequency)
        place = f"reference frequency {self.frequency[0] / 1e9:.6g} GHz"
        if self.n_channels == 1:
            return place
        return f"Taylor term {channel} (of 0 to {self.n_channels - 1}), {place}"

    def ending(self, channel):
        """``"_channel_3"``, the end of the name of a figure of one channel, or
        ``"_taylor_term_1"``; ``""`` for the only channel.

        Parameters
        ----------
        channel : int
        """
        name = self.axis_name.lower().replace(" ", "_")
        return f"_{name}_{channel}" if self.n_channels > 1 else ""

    def in_channel(self, channel):
        """``" in channel 3 (of 0 to 11), 3.05 GHz"`` or ``" at 3.05 GHz"``, to follow a
        value or a name.

        Parameters
        ----------
        channel : int
        """
        if self.n_channels > 1:
            return f" in {self.channel_text(channel)}"
        article = "the " if self.axis == "taylor_term" else ""
        return f" at {article}{self.channel_text(channel)}"

    def is_signed(self, channel, stokes):
        """Whether an image can hold sources below 0: all but the total intensity, and all
        Taylor terms but the first one.

        Parameters
        ----------
        channel : int
        stokes : str
        """
        if self.axis == "taylor_term" and channel > 0:
            return True
        return stokes not in ("I", "XX", "YY", "RR", "LL")

    def planes(self, name, channel, stokes=None):
        """The planes ``(polarization, l, m)`` of an image in one channel, or one of them,
        in memory, for reading only: the last ones are kept for who takes them next. Who
        takes the planes of a large image one after the other needs the memory of one or two,
        if they have chunks of their own in its file.

        Parameters
        ----------
        name : str
            Of the variable.
        channel : int
        stokes : str, optional
            Only this plane.
        """
        image = self.images[name]
        of_channel = image.isel({self.axis: channel}, missing_dims="ignore")
        key = name
        if not (
            stokes is None or (name, channel) in self._kept or can_be_kept(of_channel)
        ):
            part = _chunk_with(image, "polarization", self.stokes.index(stokes))
            key, image = (name, part.start), image.isel(polarization=part)
        planes = self._kept_planes(key, image, channel, self.axis)
        return planes if stokes is None else planes.sel(polarization=stokes)

    def image_of(self, name, channel):
        """The planes of an image in a channel, an ``xarray.DataArray``: in memory, for
        reading only, if they are small enough to be kept, else lazily opened.

        Parameters
        ----------
        name : str
        channel : int
        """
        image = self.images[name].isel({self.axis: channel}, missing_dims="ignore")
        is_image = {"l", "m"} <= set(image.dims)
        return self.planes(name, channel) if is_image and can_be_kept(image) else image

    def images_of(self, channel):
        """All images of a channel, each as :meth:`image_of` gives it, an
        ``xarray.Dataset``.

        Parameters
        ----------
        channel : int
        """
        images = self.images.isel({self.axis: channel}, missing_dims="ignore")
        return images.assign({name: self.image_of(name, channel) for name in images})

    def _kept_planes(self, name, image, index, axis):
        """The planes of a lazily opened ``image`` at an ``index`` of an ``axis`` in memory:
        those that are kept under this ``name``, or from its file."""
        key = (name, index)
        if key not in self._kept:
            self._read(name, image, index, axis)
        self._kept[key] = planes = self._kept.pop(key)  # the last one to be deleted
        return planes

    def _make_room(self, n_bytes):
        """Release the oldest planes until so many bytes more can be kept. The planes that
        were taken last stay in any case, until :meth:`release_large_planes`: who compares
        two large images plane by plane does not read them again and again."""
        while (
            len(self._kept) > 1
            and sum(kept.nbytes for kept in self._kept.values()) + n_bytes > _KEPT_BYTES
        ):
            del self._kept[next(iter(self._kept))]

    def release_planes(self, largest=0):
        """Give the memory of the planes back that are kept for the next section.

        Parameters
        ----------
        largest : int, optional
            The planes of an image that have not more bytes stay in memory.
        """
        for kept in (self._kept, self._primary_beam, self._relative_noise):
            for key, planes in list(kept.items()):
                if planes is not None and planes.nbytes > largest:
                    del kept[key]

    def release_large_planes(self):
        """Give the memory of the planes back that are too large to be kept for the next
        section of a report."""
        self.release_planes(int(_PART_FOR_AN_IMAGE * _KEPT_BYTES))

    def _read(self, name, image, index, axis):
        """Read the planes of an ``image`` at an ``index`` of an ``axis`` and those after it
        in the same chunk of the file, and keep them under a ``name``."""
        image = image.transpose(..., "l", "m")
        if axis not in image.dims:
            self._make_room(image.nbytes)
            self._kept[name, index] = image.load()
            return
        most = int(_PART_FOR_AN_IMAGE * _KEPT_BYTES * image.sizes[axis] / image.nbytes)
        end = min(_chunk_with(image, axis, index).stop, index + max(1, most))
        planes = image.isel({axis: slice(index, end)})
        self._make_room(planes.nbytes)
        planes = planes.load()
        for number in range(index, end):
            self._kept[name, number] = planes.isel({axis: number - index})

    def blocks_of_channels(self, name):
        """The channels of an image as slices, each with those of one chunk of its file
        (:func:`chunks_along`).

        Parameters
        ----------
        name : str
            Of the variable.
        """
        return chunks_along(self.images[name], self.axis)

    def farthest_from_zero(self, name):
        """The value of each pixel of an image that is farthest from 0 over the channels,
        with its sign.

        Each chunk of the file is read once and its channels are taken one after the other:
        the memory holds the channels of one chunk, twice while they are read, and two
        images.

        Parameters
        ----------
        name : str
            Of the variable.

        Returns
        -------
        xarray.DataArray, (polarization, l, m)
            In memory; NaN where no channel has a value.
        """
        image = self.images[name].transpose(self.axis, ..., "l", "m")
        extremes = []

        def take(channels):
            for planes in channels:
                if not extremes:
                    extremes.extend([planes.copy(), planes.copy()])
                    continue
                for extreme, farther in zip(extremes, (np.fmax, np.fmin), strict=True):
                    farther(extreme, planes, out=extreme)

        for block in self.blocks_of_channels(name):
            take(image.isel({self.axis: block}).values)
        for largest, smallest in zip(*extremes, strict=True):
            np.copyto(largest, smallest, where=-smallest > largest)
        return image.isel({self.axis: 0}, drop=True).copy(data=extremes[0])

    @cached_property
    def frame(self):
        """The unit in which all texts of a report give the places in the image, a
        :class:`~astroviper.distributed_applications.reports.figure_style.SkyFrame`."""
        from astroviper.distributed_applications.reports.figure_style import sky_frame

        return sky_frame(self.l, self.m)

    def place_text(self, l, m):  # noqa: E741
        """A place in the image in words, as ``"4 arcmin east and 12 arcmin south of the
        centre"``: with one unit for all places, that of the axes of the whole image.

        Parameters
        ----------
        l, m : float
            In radians.
        """
        from astroviper.distributed_applications.reports.figure_style import place_text

        return place_text(l, m, self.frame)

    def beam(self, channel):
        """The restoring beam of a channel, ``[major, minor, position angle]`` in rad.

        Parameters
        ----------
        channel : int
        """
        beams = self.images[self.beams].isel(polarization=0)
        beams = beams.isel({self.axis: channel}, missing_dims="ignore")
        return np.asarray(beams.values, dtype=np.float64)

    @cached_property
    def beams_of_channels(self):
        """The restoring beams of all channels ``[n_channels, 3]`` as :meth:`beam`; NaN for
        a channel without one, and if the run kept none."""
        if self.beams is None:
            return np.full((self.n_channels, 3), np.nan)
        beams = np.stack([self.beam(channel) for channel in range(self.n_channels)])
        return np.where((beams[:, :2] > 0).all(axis=1, keepdims=True), beams, np.nan)

    @property
    def beams_are_the_same(self):
        """Whether the restoring beams of all channels are the same, but for about 1 %;
        true without any beam."""
        beams = self.beams_of_channels
        beams = beams[np.isfinite(beams).all(axis=1)]
        if not len(beams):
            return True
        major, minor, angle = beams.T
        # The matrix of the ellipse: the angle of a round beam does not count.
        difference = major**2 - minor**2
        ellipse = np.stack(
            [
                major**2 + minor**2,
                difference * np.cos(2.0 * angle),
                difference * np.sin(2.0 * angle),
            ]
        )
        largest = np.ptp(ellipse, axis=1).max()
        return bool(largest <= 2.0 * _SAME_BEAM * ellipse[0].max())

    def beam_width(self, channel):
        """The mean full width at half maximum of the restoring beam in radians.

        Parameters
        ----------
        channel : int
        """
        return float(np.sqrt(np.prod(self.beam(channel)[:2])))

    def beams_in_a_pixel(self, channel, beam=None):
        """The area of a pixel divided by that of the restoring beam, or of another
        ``beam``.

        Parameters
        ----------
        channel : int
        beam : array_like, [3], optional
            In radians.
        """
        major, minor = (self.beam(channel) if beam is None else beam)[:2]
        area = np.pi / (4.0 * np.log(2.0)) * float(major * minor)
        return self.cell_size**2 / area

    def pixels_with_noise(self, channel):
        """The pixels of a channel that have the noise of the residual, ``[n_l, n_m]`` of
        bool; ``None`` if all have it.

        Parameters
        ----------
        channel : int
        """
        return (self.primary_beam(channel) > 0).values if self.noise_ends else None

    @property
    def noise_options(self):
        """The arguments with which another object for the images of the same run knows their
        noise as this one does, ``dict``."""
        return {
            "noise": self.noise,
            "restored_noise": self.restored_noise,
            "noise_model": self.noise_model,
            "noise_of_weights": self.noise_of_weights,
            "noise_ends": self.noise_ends,
        }

    def noise_of_residual(self, channel, stokes):
        """The noise of the residual image in Jy/beam, the rms over the planes ``stokes``;
        NaN if it is not known. The deconvolution works on this image.

        Parameters
        ----------
        channel : int
        stokes : list of str
        """
        if self.noise is None:
            return np.nan
        noise = self.noise.isel({"time": 0, self.axis: channel})
        return rms(noise.sel(polarization=stokes))

    def has_own_noise(self, channel):
        """Whether the noise of the restored image is another one than that of the
        residual, because the residual was taken to the ``restoring_beam`` of the run.

        Parameters
        ----------
        channel : int
        """
        restored = self.restored_noise
        return (
            restored is not None
            and restored.beam_of_residual(channel) is not None
            and not restored.why_unknown(channel)
        )

    def why_noise_is_unknown(self, channel):
        """Why the noise of the restored image of a run that got a ``restoring_beam`` is not
        known, to follow "The noise of the restored image is"; ``""`` if it is known.

        Parameters
        ----------
        channel : int
        """
        restored = self.restored_noise
        if restored is None or self.noise is None:
            return ""
        missing = restored.why_unknown(channel)
        if not missing:
            return ""
        return f"not known, because the run did not keep {missing}"

    def text_on_the_errors(self, channel):
        """Sentences on why there are no errors, or which ones take the place of those at
        the pixels; ``""`` if they are known.

        Parameters
        ----------
        channel : int
        """
        texts = []
        why = self.why_noise_is_unknown(channel)
        if why:
            texts.append(
                f"The noise of the restored image is {why}: its values have no errors."
            )
        is_known = self.noise is not None and not why
        if is_known and self.corrected and "PRIMARY_BEAM" not in self.images:
            texts.append(
                "The errors are those in the centre of the primary beam, because the run "
                "did not keep the primary beam (primary_beam)."
            )
        return " ".join(texts)

    def noise_of_restored(self, channel, stokes):
        """The noise of the restored image in Jy/beam before the correction for the primary
        beam, the rms over the planes ``stokes``; NaN if it is not known, and for data
        without noise (:attr:`is_without_noise`). All that is read from the restored image
        has this noise.

        Parameters
        ----------
        channel : int
        stokes : list of str
        """
        if self.is_without_noise:
            return np.nan
        return self.measured_noise_of_restored(channel, stokes)

    def measured_noise_of_restored(self, channel, stokes):
        """The measured noise of the restored image, as :meth:`noise_of_restored`: that of
        the residual, but for a run that got a ``restoring_beam`` (:meth:`has_own_noise`),
        for which it can be unknown (:meth:`why_noise_is_unknown`).

        Parameters
        ----------
        channel : int
        stokes : list of str
        """
        if self.why_noise_is_unknown(channel):
            return np.nan
        if not self.has_own_noise(channel) or self.noise is None:
            return self.noise_of_residual(channel, stokes)
        if self.noise_model is not None:
            levels = self.noise_model.restored_levels.isel(time=0, taylor_term=channel)
            return rms(levels.sel(polarization=stokes))
        return rms([self.restored_noise.level(channel, label) for label in stokes])

    def noise_for_limits(self, channel, stokes):
        """The noise with which the values of a restored image that is not corrected for the
        primary beam are compared: :meth:`measured_noise_of_restored`, or that of the residual
        where it is not known. A comparison with NaN is false at every pixel.

        Parameters
        ----------
        channel : int
        stokes : list of str
        """
        if self.why_noise_is_unknown(channel):
            return self.noise_of_residual(channel, stokes)
        return self.measured_noise_of_restored(channel, stokes)

    @property
    def is_without_noise(self):
        """Whether these are simulated data without noise: what is measured as the noise of
        the residual is then what the deconvolution left.

        It is far below the noise that the weights give. Where that is not known, a residual
        that is 0 at every pixel of one Stokes plane, but not of all, tells it as well.
        """
        if not self.is_simulated:
            return False
        ratio = self._residual_times_noise_of_weights
        is_known = np.isfinite(ratio)
        if is_known.any():
            return bool((ratio[is_known] < _WITHOUT_NOISE).all())
        if self.noise is None:
            return False
        measured = self.noise.isel(time=0).transpose(self.axis, "polarization").values
        return bool(((measured == 0).any(axis=1) & (measured > 0).any(axis=1)).any())

    @property
    def text_without_noise(self):
        """The first sentence on data without noise (:attr:`is_without_noise`)."""
        if np.isfinite(self._residual_times_noise_of_weights).any():
            return (
                "The data have less noise than their weights say, for example simulated "
                "data without noise."
            )
        return "The data were simulated without noise."

    @property
    def times_noise_of_weights(self):
        """The noise of the residual divided by the one that the weights of the visibilities
        give it, ``[n_channels, n_stokes]``; NaN where one of them is not known."""
        return self._residual_times_noise_of_weights

    @cached_property
    def restored_times_noise_of_weights(self):
        """The measured noise of the restored image divided by the one that the weights of
        the visibilities give it, as :attr:`times_noise_of_weights`.

        A ``restoring_beam`` changes both. The factor of the calculated noise is the
        smallest one of the planes: emission that is left in a residual is smoother than
        the noise, and grows more.
        """
        ratio = self._residual_times_noise_of_weights.copy()
        for channel in filter(self.has_own_noise, range(self.n_channels)):
            growth = np.array(
                [
                    self.measured_noise_of_restored(channel, [label])
                    / self.noise_of_residual(channel, [label])
                    for label in self.stokes
                ]
            )
            ratio[channel] *= growth / np.nanmin(growth)
        return ratio

    @cached_property
    def noise_of_errors(self):
        """The noise of the restored image by which its errors are divided, in Jy/beam before
        the correction for the primary beam, ``[n_channels, n_stokes]``.

        For simulated data, whose weights are right, it is the smaller one of the measured
        noise and of that which the weights of the visibilities give: a measured noise that
        is larger holds errors of the image, which would make themselves look small. For
        others it is the measured one. NaN where it is not known, and for data without noise.
        """
        if self.is_without_noise:
            return np.full((self.n_channels, len(self.stokes)), np.nan)
        measured = np.array(
            [
                [self.measured_noise_of_restored(k, [label]) for label in self.stokes]
                for k in range(self.n_channels)
            ]
        )
        if not self.is_simulated:
            return measured
        return measured / np.fmax(self.restored_times_noise_of_weights, 1.0)

    @cached_property
    def _residual_times_noise_of_weights(self):
        ratio = np.full((self.n_channels, len(self.stokes)), np.nan)
        if self.noise is None or self.noise_of_weights is None:
            return ratio
        measured, of_weights = (
            noise.isel(time=0).transpose(self.axis, "polarization").values
            for noise in (self.noise, self.noise_of_weights)
        )
        np.divide(measured, of_weights, out=ratio, where=of_weights > 0)
        return ratio

    @property
    def has_much_noise(self):
        """Whether the measured noise of a plane is much larger than that of the weights
        (:attr:`times_noise_of_weights`), ``[n_channels, n_stokes]`` (bool)."""
        return self.times_noise_of_weights > _TIMES_NOISE_OF_WEIGHTS  # False for NaN

    @property
    def has_little_noise(self):
        """As :attr:`has_much_noise`, for a noise that is much smaller."""
        return self.times_noise_of_weights < 1.0 / _TIMES_NOISE_OF_WEIGHTS

    def text_on_much_noise(self):
        """Sentences on the planes that :attr:`has_much_noise` names, ``""`` without any."""
        planes = self._times_noise_text(self.has_much_noise)
        if not planes:
            return ""
        # The weights of simulated data are right.
        of_weights = "" if self.is_simulated else ", or the weights are too large"
        return (
            "The measured noise is much more than the weights of the visibilities give: "
            f"{planes}. The residual holds more than noise there, emission or its "
            f"sidelobes{of_weights}."
        )

    def text_on_little_noise(self):
        """Sentences on the planes that :attr:`has_little_noise` names, ``""`` without any,
        and for data without noise."""
        planes = self._times_noise_text(self.has_little_noise)
        if not planes or self.is_without_noise:
            return ""
        return (
            "The measured noise is much less than the weights of the visibilities give: "
            f"{planes}. Either the deconvolution cleaned noise: then the restored image "
            "has more noise than the residual, and the errors that the report gives for "
            "its values are too small. Or the weights are not 1 / noise squared, or the "
            "data are simulated ones without noise."
        )

    def _times_noise_text(self, is_told):
        """The planes and channels for which ``is_told`` ``[n_channels, n_stokes]`` is true,
        each plane with the ratio of its noises that is farthest from 1; ``""`` without
        any."""
        from astroviper.distributed_applications.reports.figure_style import number_text

        texts = []
        for index, label in enumerate(self.stokes):
            channels = np.flatnonzero(is_told[:, index])
            if not len(channels):
                continue
            ratios = self.times_noise_of_weights[channels, index]
            farthest = ratios[np.argmax(np.abs(ratios - 1.0))]
            limit = ("up to " if farthest > 1 else "down to ") * (len(channels) > 1)
            texts.append(
                f"{plane_name(label)} {limit}{number_text(farthest, 2)} times"
                f"{self.in_channels(channels)}"
            )
        return "; ".join(texts)

    def limit_of_noise(
        self, n_pixels, channels=None, *, of_residual=False, is_length=False
    ):
        """The multiple of the noise that noise alone passes anywhere in some planes only
        with a chance of 1 %: what is above it is no peak of the noise
        (:func:`~astroviper.processing_functions.image_analysis.noise_peaks.limit_of_noise`).

        Parameters
        ----------
        n_pixels : array_like of int, [n_channels, n_planes]
            The number of the pixels that are searched in each plane.
        channels : sequence of int, optional
            All by default.
        of_residual : bool, optional
            Whether they are planes of the residual, whose noise has another beam than that
            of the restored image if the run got a ``restoring_beam``.
        is_length : bool, optional
            Whether they hold the lengths of the vectors of two planes, as multiples of the
            noise of one of them.

        Returns
        -------
        float
            Rounded up to the tenth that the texts give; at least 5.
        """
        from astroviper.processing_functions.image_analysis.noise_peaks import (
            limit_of_noise,
        )

        def width(channel):
            if of_residual and self.restored_noise is not None:
                beam = self.restored_noise.beam_of_residual(channel)
                if beam is not None:
                    return float(np.sqrt(np.prod(beam[:2])))
            return np.nan if self.beams is None else self.beam_width(channel)

        channels = range(self.n_channels) if channels is None else channels
        widths = np.array([width(channel) for channel in channels]) / self.cell_size
        limit = limit_of_noise(n_pixels, widths[:, np.newaxis], is_length)
        return float(np.ceil(10.0 * limit - 1e-6) / 10.0)

    def limits_of_planes(self, channels):
        """The multiples of the noise that noise alone hardly passes in the restored planes of
        some channels (:meth:`limit_of_noise`), ``{plane: multiple}``: for each Stokes plane,
        and for the length of the linear polarization if there are Q and U. All pixels of the
        image count, also those that the primary beam leaves out.

        Parameters
        ----------
        channels : list of int
        """
        from astroviper.processing_functions.image_analysis.known_sky_comparison import (
            LINEAR_POLARIZATION,
        )

        n_pixels = np.full((len(channels), len(self.stokes)), len(self.l) * len(self.m))
        limits = dict.fromkeys(self.stokes, self.limit_of_noise(n_pixels, channels))
        if {"Q", "U"} <= set(self.stokes):
            limits[LINEAR_POLARIZATION] = self.limit_of_noise(
                n_pixels[:, :1], channels, is_length=True
            )
        return limits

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
        if self.is_without_noise:
            return np.nan
        if self.noise_model is not None:
            return self._noise_of_a_term(channel, stokes)
        return self._at_the_pixels(self.noise_of_restored(channel, stokes), channel)

    def _at_the_pixels(self, noise, channel):
        """A noise before the correction for the primary beam at the pixels of the restored
        image: a plane if this is corrected."""
        if np.isfinite(noise) and self.corrected and "PRIMARY_BEAM" in self.images:
            return noise / self.primary_beam(channel)
        return noise

    def depth_of(self, channel, stokes):
        """What is so faint in Jy/beam that it hardly counts in a restored image, as
        :meth:`noise_of`: its noise, or for data without noise the rms of what the
        deconvolution left in the residual. That of the residual takes the place of a noise
        that is not known.

        Parameters
        ----------
        channel : int
        stokes : list of str
        """
        if self.is_without_noise or self.why_noise_is_unknown(channel):
            left = self.noise_for_limits(channel, stokes)
            return self._at_the_pixels(left, channel)
        return self.noise_of(channel, stokes)

    def name_of_depth(self, channel):
        """What :meth:`depth_of` is, as a part of a sentence.

        Parameters
        ----------
        channel : int
        """
        if self.is_without_noise:
            return "the rms of the residual"
        if self.why_noise_is_unknown(channel):
            return "the noise of the residual"
        return "the noise"

    def field_and_depth(self, channel, planes, region=None):
        """The entry ``"electric_field"`` of a panel of
        :func:`~astroviper.distributed_applications.reports.report_plots.plot_sky_images`.

        Parameters
        ----------
        channel : int
        planes : sequence of xarray.DataArray, [2]
            Stokes Q and U, of the pixels of the ``region``.
        region : dict of {str: slice}, optional
            Of the ``l`` and ``m`` axes; by default the image.

        Returns
        -------
        tuple
            The planes, and above what the lines are drawn: a number or a plane from
            :meth:`depth_of`, ``None`` if it is not known.
        """
        depth = self.depth_of(channel, ["Q", "U"])
        if np.ndim(depth) and region is not None:
            depth = depth.isel(region)
        if not np.isfinite(depth).any():
            depth = None
        return (*planes, depth)

    def noise_of_colors(self, channel, stokes):
        """The noise that the scale of colors of the restored image begins with, before the
        correction for the primary beam.

        Without a noise it is the rms of the residual: what is fainter in the image is
        nothing but what the deconvolution left (:meth:`depth_of`).

        Parameters
        ----------
        channel : int
        stokes : list of str

        Returns
        -------
        dict
            The entries ``"noise"`` in Jy/beam, ``None`` if there is none, ``"has_noise"``,
            whether it is that of the image, and ``"noise_name"`` (:meth:`name_of_depth`) of
            a panel of
            :func:`~astroviper.distributed_applications.reports.report_plots.plot_sky_images`.
        """
        noise = self.noise_of_restored(channel, stokes)
        has_noise = bool(np.isfinite(noise))
        if not has_noise:
            noise = self.noise_of_residual(channel, stokes)
        return {
            "noise": float(noise) if np.isfinite(noise) and noise > 0 else None,
            "has_noise": has_noise,
            "noise_name": self.name_of_depth(channel),
        }

    def _noise_of_a_term(self, term, stokes):
        """As :meth:`noise_of`, from the ``noise_model``."""
        import xarray as xr

        variance = self.noise_model.covariance(term, term, stokes, self.corrected)
        noise = np.sqrt(variance)
        if np.ndim(noise) == 0:
            return float(noise)
        pixels = {"l": self.l, "m": self.m}
        return xr.DataArray(noise, dims=("l", "m"), coords=pixels)

    def relative_noise(self, channel):
        """The noise of the restored image at its pixels as a multiple of the smallest one,
        with the dimensions ``(l, m)``, the same for all Stokes planes; ``None`` for an
        image that has the same noise at all pixels. Of an image that is corrected for the
        primary beam it is known without the noise itself.

        Parameters
        ----------
        channel : int
        """
        if channel not in self._relative_noise:
            noise = None
            if self.noise_model is not None:
                noise = self._noise_of_a_term(channel, self.stokes)
            elif self.corrected and "PRIMARY_BEAM" in self.images:
                noise = 1.0 / self.primary_beam(channel)
            if np.ndim(noise):
                noise = (noise / float(noise.min())).astype(np.float32)
            else:
                noise = None
            # That of the last channel only.
            self._relative_noise = {channel: noise}
        return self._relative_noise[channel]

    @property
    def text_on_blank_pixels(self):
        """The sentence on the grey pixels of the images, for the figures."""
        if self.corrected and "PRIMARY_BEAM" in self.images:
            limit = f"{self.primary_beam_limit:g}"
            return f"Grey: no value, because the primary beam is below {limit}."
        return "Grey: pixels without a value."

    def noise_of_sum(self, channel, stokes, n_pixels):
        """The noise in Jy of the flux in ``n_pixels`` pixels of a restored plane before the
        correction for the primary beam, for a residual whose noise is independent from
        beam to beam; NaN if it is not known, and for data without noise. A
        ``restoring_beam`` changes the noise and the beam of the residual, not its flux.

        Parameters
        ----------
        channel : int
        stokes : str
        n_pixels : array_like of int
        """
        if self.is_without_noise:
            return np.full(np.shape(n_pixels), np.nan)
        return self._depth_of_sum(channel, stokes, n_pixels)

    def _depth_of_sum(self, channel, stokes, n_pixels):
        """As :meth:`noise_of_sum`, also for data without noise: from the rms of what the
        deconvolution left."""
        beam = None
        if self.restored_noise is not None:
            beam = self.restored_noise.beam_of_residual(channel)
        n_beams = np.maximum(1.0, n_pixels * self.beams_in_a_pixel(channel, beam))
        return self.noise_of_residual(channel, [stokes]) * np.sqrt(n_beams)

    def noise_on_the_sky(self, channel, stokes, places):
        """The noise in Jy/beam of the restored image that is corrected for the primary
        beam, for one Stokes plane at the pixels ``places [n, 2]``.

        Parameters
        ----------
        channel : int
        stokes : str
        places : array_like of int, [n, 2]
        """
        pixels = tuple(np.asarray(places).T)
        if self.noise_model is not None and not self.is_without_noise:
            variance = self.noise_model.covariance(channel, channel, [stokes], True)
            shape = (len(self.l), len(self.m))
            return np.sqrt(np.broadcast_to(variance, shape)[pixels])
        noise = np.full(len(places), self.noise_of_restored(channel, [stokes]))
        if "PRIMARY_BEAM" in self.images:
            noise = noise / self.primary_beam(channel).values[pixels]
        return noise

    def primary_beam(self, channel):
        """The primary beam of a channel where it is not below the limit, else NaN.

        Parameters
        ----------
        channel : int
        """
        if channel not in self._primary_beam:
            # Of a large image only this plane is read.
            level = self.image_of("PRIMARY_BEAM", channel)
            level = level.isel(polarization=0, drop=True)
            level = level.where(level >= self.primary_beam_limit).load()
            # That of the last channel only.
            self._primary_beam = {channel: level}
        return self._primary_beam[channel]

    def apparent(self, channel, stokes=None):
        """The restored planes that are not corrected for the primary beam, whose noise is
        the same at all places.

        Parameters
        ----------
        channel : int
        stokes : str, optional
            Only this plane.
        """
        if "SKY_RESTORED" in self.images:
            return self.planes("SKY_RESTORED", channel, stokes)
        planes = self.planes(self.restored, channel, stokes)
        if not self.corrected or "PRIMARY_BEAM" not in self.images:
            return planes
        return planes * self.primary_beam(channel)

    def model_in_sources(self, channel):
        """What part of the model of a channel lies in sources above 5 times the noise
        (:func:`~astroviper.processing_functions.image_analysis.bright_sources.model_flux_in_sources`).

        Parameters
        ----------
        channel : int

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
        has_beam = "PRIMARY_BEAM" in self.images
        in_sources = {}
        for label in self.stokes:
            found = model_flux_in_sources(
                self.planes("SKY_MODEL", channel, label),
                self.apparent(channel, label),
                xr.DataArray(self.noise_for_limits(channel, [label])),
                self.beam_width(channel) / self.cell_size,
                level=self.primary_beam(channel) if has_beam else None,
            )
            in_sources[label] = ModelInSources(
                float(found["FLUX"]),
                float(found["PART_IN_SOURCES"]),
                self.noise_of_residual(channel, [label]),
                float(found["FLUX_IN_SOURCES"]),
            )
        return in_sources

    def left_in_residual(self, sources):
        """The flux of ``sources`` that is left in the residual, a
        :class:`LeftInResidual`, or ``None`` if the run did not keep what this needs.

        Parameters
        ----------
        sources : Sources or None
        """
        from astroviper.processing_functions.image_analysis.bright_sources import (
            flux_of_sources,
        )

        if (
            sources is None
            or not len(sources.places)
            or not {"SKY_RESIDUAL", self.restored} <= set(self.images)
            or self.noise is None
        ):
            return None
        channel = sources.channel
        width = self.beam_width(channel) / self.cell_size
        on_sky = np.ones((len(self.l), len(self.m)))
        if "PRIMARY_BEAM" in self.images:
            on_sky = 1.0 / self.primary_beam(channel).values
        beam = None
        if self.restored_noise is not None:
            beam = self.restored_noise.beam_of_residual(channel)
        left, flux = [], []
        for label in self.stokes:
            residual = self.planes("SKY_RESIDUAL", channel, label).values
            sums, n_pixels = flux_of_sources(residual * on_sky, sources.regions, width)
            left.append(sums * self.beams_in_a_pixel(channel, beam))
            restored = self.apparent(channel, label).values
            sums, _ = flux_of_sources(restored * on_sky, sources.regions, width)
            flux.append(sums * self.beams_in_a_pixel(channel))
        noise = [
            self._depth_of_sum(channel, label, n_pixels)
            * on_sky[tuple(sources.places.T)]
            for label in self.stokes
        ]
        return LeftInResidual(*(np.transpose(rows) for rows in (left, flux, noise)))

    def residual_in_noise(self, channel, label):
        """A plane of the residual ``[n_l, n_m]`` as multiples of its noise at each
        pixel.

        Parameters
        ----------
        channel : int
        label : str
            Of the Stokes plane.
        """
        if self.noise_model is not None:
            index = self.stokes.index(label)
            plane = self.noise_model.flat_residual(channel, index)
        else:
            plane = self.planes("SKY_RESIDUAL", channel, label).values
        return plane / self.noise_of_residual(channel, [label])

    def largest_residual(self, peaks):
        """The largest residual of all channels and Stokes planes as a multiple of the
        noise.

        Parameters
        ----------
        peaks : xarray.DataArray or None
            The value of each plane of the residual that is farthest from 0, with the
            dimensions of ``noise``. Taylor terms are few: their images are read.

        Returns
        -------
        LargestResidual or None
            ``None`` if the noise or the ``peaks`` are not known or the run did not keep the
            residual.
        """
        if self.noise is None or "SKY_RESIDUAL" not in self.images:
            return None
        if self.axis == "frequency":
            if peaks is None:
                return None
            peaks, noise = (
                values.isel(time=0).transpose(self.axis, "polarization").values
                for values in (peaks, self.noise)
            )
            times_noise = np.full(peaks.shape, np.nan)
            np.divide(np.abs(peaks), noise, out=times_noise, where=noise > 0)
        else:
            # One plane after the other: all of a large image do not fit into the memory.
            times_noise = np.array(
                [
                    [
                        np.nanmax(np.abs(self.residual_in_noise(term, label)))
                        for label in self.stokes
                    ]
                    for term in range(self.n_channels)
                ]
            )
        if not np.isfinite(times_noise).any():
            return None
        channel, index = np.unravel_index(np.nanargmax(times_noise), times_noise.shape)
        label = self.stokes[index]
        size = np.abs(self.residual_in_noise(channel, label))
        pixels, n_pixels = self.pixels_with_noise(channel), size.size
        if pixels is not None:
            size, n_pixels = np.where(pixels, size, np.nan), np.count_nonzero(pixels)
        pixel = np.unravel_index(np.nanargmax(size), size.shape)
        value = self.planes("SKY_RESIDUAL", channel, label).values[pixel]
        limit = self.limit_of_noise(
            n_pixels * np.isfinite(times_noise), of_residual=True
        )
        return LargestResidual(
            float(size[pixel]),
            float(value),
            int(channel),
            label,
            tuple(int(place) for place in pixel),
            limit,
            int(np.count_nonzero(times_noise > limit)),
        )


class Sources(NamedTuple):
    """The brightest sources of a channel, from the brightest one on the sky on.

    ``places`` holds the pixels ``(l, m)`` of their maxima, ``regions`` the number of the
    source of each pixel (0 outside of all sources), ``image`` the name of the image in
    which they were found, ``is_extended`` whether a source is larger than the beam, and
    ``noise`` that of the image before the correction for the primary beam, or its robust
    rms if it is not known; 0 for a model."""

    channel: int
    places: np.ndarray
    regions: np.ndarray
    image: str
    is_extended: np.ndarray
    noise: float = 0.0


def find_sources(images, channel):
    """The sources of a channel that are brighter than :data:`SOURCE_TIMES_NOISE` times
    the noise (:func:`~astroviper.processing_functions.image_analysis.bright_sources.brightest_sources`),
    or ``None`` without an image that shows the sky.

    They are sought in Stokes I of the image that is not corrected for the primary beam,
    where the primary beam is not below the limit; in the model without a restored image.
    Without Stokes I the first plane takes its place, without its sign. Where the noise is
    not known, the robust rms of the image takes its place. Of many sources those are
    taken that have the :data:`MAX_SOURCES` highest peaks there, and in addition those of
    the three with the most flux that are not among them.

    Parameters
    ----------
    images : RunImages
    channel : int
    """
    from astroviper.processing_functions.image_analysis.bright_sources import (
        brightest_sources,
        flux_of_sources,
    )

    label = images.stokes[images.first_plane]
    if images.beams is None or not np.isfinite(images.beam_width(channel)):
        return None
    if images.restored in images.images:
        image, brightness = images.restored, images.apparent(channel, label)
        noise = images.measured_noise_of_restored(channel, [label])
        if not np.isfinite(noise):
            noise = robust_rms(brightness.values, images.pixels_with_noise(channel))
    elif "SKY_MODEL" in images.images:
        image, noise = "SKY_MODEL", np.nan
        brightness = images.planes(image, channel, label)
    else:
        return None
    if "PRIMARY_BEAM" in images.images:
        brightness = brightness.where(images.primary_beam(channel) > 0)
    if images.first_is_signed:
        brightness = np.abs(brightness)
    width = images.beam_width(channel) / images.cell_size
    places, regions = brightest_sources(
        brightness.values,
        noise,
        width,
        MAX_SOURCES,
        peak_times_noise=SOURCE_TIMES_NOISE,
    )
    pixels = tuple(places.T)
    peak = brightness.values[pixels]
    sums, n_pixels = flux_of_sources(brightness.values, regions, width)
    in_a_pixel = images.beams_in_a_pixel(channel)
    # Not a source of nearly the size of the beam whose flux the noise makes larger.
    excess = sums * in_a_pixel - peak
    error = np.nan_to_num(noise) * np.sqrt(n_pixels * in_a_pixel)
    is_extended = excess > np.maximum(
        (TIMES_FLUX_OF_BEAM - 1.0) * peak, CLEAR_TIMES_NOISE * error
    )
    is_extended &= image != "SKY_MODEL"
    if "PRIMARY_BEAM" in images.images:
        # The numbers follow the brightness that the tables show.
        on_sky = peak / images.primary_beam(channel).values[pixels]
        order = np.argsort(-on_sky, kind="stable")
        number = np.zeros(len(order) + 1, dtype=regions.dtype)
        number[order + 1] = np.arange(1, len(order) + 1)
        places, regions = places[order], number[regions]
        is_extended = is_extended[order]
    noise = float(np.nan_to_num(noise))
    return Sources(channel, places, regions, image, is_extended, noise)
