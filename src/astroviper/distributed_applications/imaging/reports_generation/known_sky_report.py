"""The section of a report that compares the images of a run with the known sky."""

from __future__ import annotations

import contextlib
from functools import cached_property, partial
from typing import NamedTuple

import numpy as np

from astroviper.distributed_applications.imaging.reports_generation.imaging_report import (
    LEVEL_OF_EMISSION,
    MAX_CHANNELS_IN_TABLES,
    TEXT_ON_THE_NOISE_OF_A_LENGTH,
)
from astroviper.distributed_applications.imaging.reports_generation.run_images import (
    CLEAR_TIMES_NOISE,
    RunImages,
    and_text,
    can_be_kept,
    plane_name,
    planes_text,
    rms,
    sentence,
    times_noise_text,
)
from astroviper.distributed_applications.reports.report import file_name
from astroviper.processing_functions.image_analysis.known_sky_comparison import (
    LINEAR_POLARIZATION,
    blocks_of_rows,
)

# What the true sky holds counts from so many times the noise on: the region of the
# figures holds it, its sources are sought down to it, and the angle of the linear
# polarization is compared there. A channel whose true sky is nowhere so bright has no
# error in parts of its peak: it would only be the noise divided by the noise.
BRIGHT_TIMES_NOISE = 10.0
# The same for the sources without a noise, as a part of the peak.
_LEVEL_OF_SOURCES = 1e-3
# An image that is wider than so many beams gets pictures of its parts: so many beams
# about a compact source, and about another place.
MAX_BEAMS_IN_IMAGE = 80
BEAMS_ABOUT_A_SOURCE = 8
BEAMS_IN_ZOOM = 24
# An extended source whose peak is below this part of that of the image gets a picture in
# each image: its error as a part of the brightest source says nothing about it.
_PART_OF_A_FAINT_SOURCE = 0.1
# The pixels of an extended source: those where the true sky with the beam is above this part
# of its peak.
_INSIDE_OF_A_SOURCE = 0.01
# The names of these pictures in that of the whole region.
_LETTERS = "ABC"
# The rms of F that the noise alone gives, for the tables, and what the errors of the linear
# polarization are multiples of.
_RMS_OF_THE_NOISE = "rms of F from the noise"
TEXT_ON_A_LENGTH = (
    "The errors of the linear polarization are multiples of the noise of Stokes Q and U; the "
    "rms length of a vector of two such noises is 1.41 times this noise."
)
# A smaller part of the peak is the rounding of images in single precision.
_ROUNDING = 1e-6
# A plane has no flux in a region if it is less than this part of that of the plane with the
# most flux: the rounding.
_NO_FLUX = 1e-3
# A flux that is wrong by more than the first part of the true flux is told on the first
# screen of the report, and by more than the second one it stands out there.
_WRONG_FLUX = 0.02
_VERY_WRONG_FLUX = 0.05
# A plane of the true sky that is further away from its channel than this part of the
# frequency is told at the start of the report: sources have other fluxes there.
_FAR_IN_FREQUENCY = 0.01
# The measured noise and that of the weights are called the same if they differ by less than
# this part.
_SAME_NOISE = 0.05
# The error with the largest multiple of the noise is told beside the largest one if this is
# more than so many times as large.
_CLEARLY_LARGER = 1.1
# The channel with the largest error has figures of its own if this error is more than so
# many times that of the channel with the most flux: else the figures say the same.
_MUCH_LARGER = 1.5
# At most this many channels of a cube are compared, evenly spread over the band.
MAX_COMPARED_CHANNELS = 64
# At most this many compact sources of the known sky are compared; the brightest of them
# are listed.
MAX_COMPARED_SOURCES = 50
MAX_LISTED_SOURCES = 10
# A compact source is less than a dot of the picture of a wide image: circles about the
# brightest ones show where they are.
MAX_CIRCLED_SOURCES = 20


def open_known_sky(known_sky_image, img_xds):
    """Open an image of the known sky that a report can compare with an image.

    Parameters
    ----------
    known_sky_image : str
        Path of the image of the known sky.
    img_xds : xarray.Dataset
        The image, or an empty one, with the coordinates ``polarization``, ``l`` and ``m``.

    Returns
    -------
    known_sky_xds : xarray.Dataset
        Lazily opened, with the variable ``SKY`` in Jy/pixel.
    frames : str
        What
        :func:`~astroviper.processing_functions.image_analysis.known_sky_comparison.check_known_sky_grid`
        returns.

    Raises
    ------
    ValueError
        If there is no image at this path, or if it has no sky in Jy/pixel, no Stokes plane
        of the image or other pixels. The text tells what is needed.
    """
    from xradio.image import open_image

    from astroviper.processing_functions.image_analysis.known_sky_comparison import (
        check_known_sky_grid,
    )

    name = file_name(known_sky_image)
    try:
        known_sky_xds = open_image(known_sky_image, do_sky_coords=False)
    except Exception as error:  # each file format has its own errors
        raise ValueError(
            f"{name} cannot be opened as an image ({type(error).__name__})."
        ) from error
    if "SKY" not in known_sky_xds:
        raise ValueError(
            f"{name} has no variable SKY, the sky in Jy/pixel, as simulate_processing_set "
            "takes and writes it."
        )
    known_stokes, stokes = (
        [str(label) for label in xds["polarization"].values]
        for xds in (known_sky_xds, img_xds)
    )
    if not set(known_stokes) & set(stokes):
        raise ValueError(
            f"{name} has the planes {', '.join(known_stokes)}, the image "
            f"{', '.join(stokes)}."
        )
    try:
        return known_sky_xds, check_known_sky_grid(known_sky_xds, img_xds)
    except ValueError as error:
        raise ValueError(_text_on_other_pixels(name, img_xds, error)) from None


def _text_on_other_pixels(name, img_xds, difference):
    """What is needed of a known sky whose pixels are not those of the image."""
    from astroviper.distributed_applications.reports.figure_style import (
        angle_unit,
        number_text,
    )
    from astroviper.processing_functions.visibility_prediction.image_point_sources import (
        image_reference_direction,
    )

    places = [img_xds[axis].values for axis in ("l", "m")]
    size = [len(axis) for axis in places]
    cells = [float(axis[1] - axis[0]) for axis in places]
    unit, factor = angle_unit(abs(cells[0]), beam=True)
    params = {"image_store": "sky.img.zarr", "image_size": size, "cell_size": cells}
    frame, centre = "", None
    with contextlib.suppress(ValueError):  # an image in another projection than SIN
        centre = image_reference_direction(img_xds)
    if centre is not None:
        direction, frame = centre
        params["phase_direction"] = np.asarray(direction).tolist()
        frame = f" (a direction in {frame})"
    return (
        f"{name} has other pixels than the image: {difference}. The image has {size[0]} "
        f"\N{MULTIPLICATION SIGN} {size[1]} pixels of {number_text(abs(cells[0]) * factor)} "
        f"{unit}. The true sky needs the same cells at the same places, and may have more or "
        "fewer of them. simulate_processing_set writes it with sky_image_params = "
        f"{params}{frame}."
    )


class LargestError(NamedTuple):
    """The largest error of a plane that is no peak of the noise, or else the one that is the
    largest multiple of the noise at its place.

    ``part`` is its absolute value as a part of the peak, NaN if the true sky of the channel
    is fainter than :data:`BRIGHT_TIMES_NOISE` times the noise; ``times_noise`` is the
    multiple of the noise, for the linear polarization of that of Q and U, NaN if it is not
    known; ``place`` holds ``l`` and ``m`` in radians. Noise alone hardly passes the
    ``limit``, a multiple of the noise, too
    (:meth:`~astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages.limit_of_noise`)."""

    part: float
    times_noise: float
    place: tuple
    channel: int
    limit: float

    @property
    def size(self):
        """What tells the larger one of two errors."""
        return self.part if np.isnan(self.times_noise) else self.times_noise

    @property
    def is_noise(self):
        """Whether it may be a peak of the noise."""
        return self.times_noise <= self.limit

    @property
    def is_zero(self):
        """Whether the image is that of the true sky at all pixels, but for the rounding if
        no noise tells what an error is."""
        return self.size == 0.0 or (
            np.isnan(self.times_noise) and self.part < _ROUNDING
        )

    @property
    def text(self):
        """``"0.17 % of the peak = 92 × the noise"``."""
        from astroviper.distributed_applications.reports.figure_style import part_text

        texts = []
        if np.isfinite(self.part):
            texts.append(f"{part_text(self.part)} of the peak")
        if np.isfinite(self.times_noise):
            texts.append(times_noise_text(self.times_noise))
        return " = ".join(texts)


def no_error_text(limit, name="error"):
    """``"no error above 5.8 × the noise"``.

    Parameters
    ----------
    limit : float
        Of a :class:`LargestError`.
    name : str, optional
        What the errors are called.
    """
    return f"no {name} above {times_noise_text(limit)}"


def largest_errors(numbers, channel, limits, is_bright=True, name="LARGEST_ERROR"):
    """The largest error of each plane, ``{plane: LargestError}``.

    Parameters
    ----------
    numbers : xarray.Dataset
        Of one channel, from
        :func:`~astroviper.processing_functions.image_analysis.known_sky_comparison.known_sky_error_statistics`.
    channel : int
    limits : dict
        ``{plane: multiple of the noise}`` that noise alone hardly passes.
    is_bright : bool, optional
        Whether an error is told as a part of the peak.
    name : {"LARGEST_ERROR", "CLEAREST_ERROR"}, optional
        The largest part of the peak among the errors above the limit, or the largest
        multiple of the noise. An error that is told as such a multiple alone is always the
        second one.
    """
    if not is_bright:
        name = "CLEAREST_ERROR"
    parts, times_noise, places = (
        numbers[f"{name}{end}"].transpose("polarization", ...).values
        for end in ("", "_TIMES_NOISE", "_PLACE")
    )
    planes = [str(label) for label in numbers["polarization"].values]
    return {
        plane: LargestError(
            float(parts[index]) if is_bright else np.nan,
            float(times_noise[index]),
            tuple(places[index].tolist()),
            channel,
            limits[plane],
        )
        for index, plane in enumerate(planes)
    }


class PlaneErrors(NamedTuple):
    """The errors of some ``planes`` over some channels.

    ``largest`` holds a :class:`LargestError` for each plane, and ``clearest`` that with the
    largest multiple of the noise if this is clearly another one, else ``None``: the largest
    one is then in a channel with a fainter peak, or where an image that is corrected for the
    primary beam has more noise. ``rms`` and ``noise`` are parts of the peak, NaN if the true
    sky is fainter than the noise."""

    planes: list
    largest: list
    clearest: list
    rms: np.ndarray
    noise: np.ndarray

    @property
    def is_faint(self):
        """Whether the true sky is fainter than the noise."""
        return all(np.isnan(error.part) for error in self.largest)


def errors_over_channels(statistics, limits, bright):
    """The errors over the channels whose true sky is bright enough, or over all channels if
    none is.

    Parameters
    ----------
    statistics : xarray.Dataset
        Those of a :class:`KnownSkyComparison`, or some of its planes.
    limits : dict
        ``{plane: multiple of the noise}`` that noise alone hardly passes.
    bright : numpy.ndarray of bool, [n_compared]
        Which channels are bright enough for errors as parts of their peak.

    Returns
    -------
    PlaneErrors
        The rms over the channels is that over all their compared pixels.
    """
    (axis,) = statistics["channel"].dims
    statistics = statistics.transpose(axis, "polarization", ...)
    planes = [str(label) for label in statistics["polarization"].values]
    channels = statistics["channel"].values.tolist()
    has_peak = bool(np.any(bright))
    rows = np.flatnonzero(bright) if has_peak else np.arange(len(channels))

    def errors_of(name):
        return [
            largest_errors(
                statistics.isel({axis: row}), channels[row], limits, has_peak, name
            )
            for row in rows
        ]

    largest, clearest = errors_of("LARGEST_ERROR"), errors_of("CLEAREST_ERROR")
    pairs = [
        _largest_and_clearest(
            [errors[plane] for errors in largest],
            [errors[plane] for errors in clearest],
        )
        for plane in planes
    ]
    n_compared = statistics["N_COMPARED"].values[rows]

    def over_the_pixels(values):
        if not has_peak:
            return np.full(len(planes), np.nan)
        is_known = np.isfinite(values[rows])
        total = np.sum(n_compared * values[rows] ** 2, axis=0, where=is_known)
        n_pixels = np.sum(n_compared, axis=0, where=is_known)
        mean = np.full(len(planes), np.nan)
        return np.sqrt(np.divide(total, n_pixels, out=mean, where=n_pixels > 0))

    noise = statistics["NOISE"].values / statistics["PEAK"].values[:, np.newaxis]
    return PlaneErrors(
        planes,
        *map(list, zip(*pairs, strict=True)),
        over_the_pixels(statistics["RMS_ERROR"].values),
        over_the_pixels(noise),
    )


def _largest_and_clearest(largest, clearest):
    """The largest error of some channels, and that with the largest multiple of the noise
    if it is clearly another one, else ``None``."""
    clearest = max(clearest, key=lambda error: error.size)
    clear = [
        error for error in largest if np.isfinite(error.part) and not error.is_noise
    ]
    if not clear:
        return clearest, None
    largest = max(clear, key=lambda error: error.part)
    is_another = largest.part > _CLEARLY_LARGER * clearest.part
    return largest, clearest if is_another else None


class RegionFluxes(NamedTuple):
    """The fluxes in Jy of the ``planes`` of an image in a region.

    ``name`` says which region it is, as ``"the brightest extended source"``. ``known`` is
    the flux of the true sky with the beam, ``restored`` that of the restored image, and
    ``noise`` one standard deviation of it, NaN if it is not known. All are sums over the
    compared pixels."""

    name: str
    planes: list
    known: np.ndarray
    restored: np.ndarray
    noise: np.ndarray

    @property
    def difference(self):
        """What the image has too much."""
        return self.restored - self.known

    @property
    def has_flux(self):
        """Whether the true sky has a flux in a plane that is more than the rounding and the
        noise: without one there is no error in per cent."""
        size = np.abs(self.known)
        return (size > _NO_FLUX * np.nanmax(size, initial=0.0)) & ~(
            size < CLEAR_TIMES_NOISE * self.noise
        )

    @property
    def of_true(self):
        """The difference as a part of the true flux, NaN without one."""
        part = np.full(len(self.planes), np.nan)
        return np.divide(self.difference, self.known, out=part, where=self.has_flux)

    @property
    def times_noise(self):
        """The difference as a multiple of its noise, NaN if this is not known."""
        multiple = np.full(len(self.planes), np.nan)
        return np.divide(
            self.difference, self.noise, out=multiple, where=self.noise > 0
        )

    @property
    def is_wrong(self):
        """Whether flux of a plane is missing or false: more than :data:`CLEAR_TIMES_NOISE`
        times the noise of the sum, and more than a reader wants to know."""
        size = np.abs(self.difference)
        largest = np.nanmax(np.abs(self.known), initial=0.0)
        least = np.where(
            self.has_flux, _WRONG_FLUX * np.abs(self.known), _NO_FLUX * largest
        )
        # A comparison with NaN, a noise that is not known, is false.
        return (size > least) & ~(size <= CLEAR_TIMES_NOISE * self.noise)

    @property
    def is_very_wrong(self):
        """Whether so much is wrong that it stands out at the start of the report."""
        largest = np.nanmax(np.abs(self.known), initial=0.0)
        of_what = np.where(self.has_flux, np.abs(self.known), largest)
        is_much = np.abs(self.difference) > _VERY_WRONG_FLUX * of_what
        return bool(np.any(self.is_wrong & is_much))

    @property
    def text(self):
        """``"the brightest extended source misses 13 % of its flux in I, 18 % in Q and 41 %
        in U"``, or what is false; ``""`` if no plane :attr:`is_wrong`."""
        from astroviper.distributed_applications.reports.figure_style import (
            brightness_text,
            part_text,
        )

        missing, too_much, turned, false = [], [], [], []
        brightest = int(np.argmax(np.nan_to_num(np.abs(self.known))))
        largest = abs(self.known[brightest])
        for plane, is_told, has_flux, known, restored in zip(
            self.planes,
            self.is_wrong,
            self.has_flux,
            self.known,
            self.restored,
            strict=True,
        ):
            if not is_told:
                continue
            found = brightness_text(restored, "Jy")
            if not has_flux:
                beside = ""
                if largest > 0:
                    part = part_text(abs(restored) / largest)
                    beside = f" ({part} of the true one in {self.planes[brightest]})"
                false.append(f"{found} in {plane}{beside}")
            elif restored * known < 0:
                true = brightness_text(known, "Jy")
                turned.append(f"{found} instead of {true} in {plane}")
            elif abs(restored) < abs(known):
                missing.append((part_text(1.0 - restored / known), plane))
            else:
                too_much.append((part_text(restored / known - 1.0), plane))

        def parts(values, what):
            (part, plane), *others = values
            texts = [f"{part} {what} in {plane}"]
            return and_text([*texts, *(f"{part} in {plane}" for part, plane in others)])

        texts = []
        if missing:
            texts.append(f"misses {parts(missing, 'of its flux')}")
        if too_much:
            texts.append(f"has {parts(too_much, 'too much flux')}")
        if turned:
            texts.append(f"has {and_text(turned)}")
        if false:
            texts.append(
                f"has a flux of {and_text(false)}, where the true sky has none"
            )
        return f"{self.name} {'; it '.join(texts)}" if texts else ""


class KnownSkyComparison(RunImages):
    """The channels of an image against the known sky.

    The numbers of the channels are made at the start, with the planes of one channel in
    memory at a time: of all channels, or of :data:`MAX_COMPARED_CHANNELS` of a cube with
    more, evenly spread over the band and with the one that has the most flux in the known
    sky.

    Parameters
    ----------
    img_xds : xarray.Dataset
        The images, as for
        :class:`~astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages`.
        Those with Taylor terms have the class
        :class:`~astroviper.distributed_applications.imaging.reports_generation.taylor_images.KnownTaylorTerms`.
    known_sky_image : str
        Image of the known sky in Jy/pixel, as
        :func:`~astroviper.distributed_applications.simulation.simulate_processing_set.simulate_processing_set`
        takes it (``sky_model_image``) or writes it (``sky_image_params``).
    primary_beam_limit : float
        The image is compared where the primary beam is not below this level.
    noise, restored_noise, noise_model, noise_of_weights, noise_ends : optional
        As for the images
        (:attr:`~astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages.noise_options`).
    turned_to_north : bool, optional
        The run had beam models: it turned Q and U of its images to north at each pixel
        after it had restored them.
    noise_of_errors : numpy.ndarray, [n_channels, n_stokes], optional
        The noise by which the errors are divided, as
        :attr:`~astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages.noise_of_errors`,
        which is the default.
    limits : dict, optional
        Those of the attribute, which are calculated by default.
    compared_pixels : callable, optional
        ``compared_pixels(channel)`` gives the pixels of the image that are compared, ``[n_l,
        n_m]`` of bool: those that several runs have. All by default.
    with_model : bool, optional
        Whether the error of the model alone is calculated, too, if the run kept its model.
        Default true.
    fft_backend : {"numpy", "scipy", "pyfftw"}
        FFT library of the convolutions.
    processing_function_threads : int
        Threads of the FFTs.

    Attributes
    ----------
    notes : list of str
        What was not compared, and why.
    planes_left_out : list of str
        The Stokes planes of the image that the known sky does not have. They are not
        compared.
    statistics : xarray.Dataset or None
        The numbers of
        :func:`~astroviper.processing_functions.image_analysis.known_sky_comparison.known_sky_error_statistics`
        with the dimension ``polarization`` and that of the channels, and the coordinate
        ``channel``; ``None`` if nothing was compared.
    pixels_hold_integrals : bool
        Whether the pixels of the known sky hold the integrals of its brightness, as those
        of an image that the simulator writes, or are point sources at their centres.
    bright : numpy.ndarray of bool, [n_compared]
        Which of these channels have a true sky that is brighter than
        :data:`BRIGHT_TIMES_NOISE` times the noise, or a noise that is not known.
    errors : dict
        ``{channel: {plane: LargestError}}``, the largest ones.
    limits : dict
        ``{plane: multiple}`` of the noise that noise alone passes anywhere in the compared
        channels only with a chance of 1 %.
    known_planes : list of numpy.ndarray of int
        The planes of the known sky whose mean each of the :attr:`frequency_of_the_channels`
        is compared with: those inside of the channel, or the nearest one.
    text_on_the_planes : str
        This in words; ``""`` if each channel has one at its own frequency.
    is_far_in_frequency : bool
        Whether a channel is compared with a plane so far away that sources with a spectrum
        have another brightness there.
    brightest, worst : int
        The channel with the most flux in the known sky, and that with the largest error
        (:class:`LargestError`) among the ``bright`` ones; the first one again if no other
        channel has an error that is more than noise.
    """

    def __init__(
        self,
        img_xds,
        known_sky_image,
        *,
        primary_beam_limit,
        noise=None,
        restored_noise=None,
        noise_model=None,
        noise_of_weights=None,
        noise_ends=False,
        turned_to_north=False,
        noise_of_errors=None,
        limits=None,
        compared_pixels=None,
        with_model=True,
        fft_backend,
        processing_function_threads,
    ):
        import xarray as xr

        super().__init__(
            img_xds,
            primary_beam_limit=primary_beam_limit,
            noise=noise,
            restored_noise=restored_noise,
            noise_model=noise_model,
            noise_of_weights=noise_of_weights,
            noise_ends=noise_ends,
        )
        self.known_sky_image = known_sky_image
        self.turned_to_north = turned_to_north
        self.is_simulated = known_sky_image is not None
        self._given_noise = noise_of_errors
        self._compared_pixels = compared_pixels
        self._with_model = with_model
        self.fft = {
            "fft_backend": fft_backend,
            "processing_function_threads": processing_function_threads,
        }
        self.notes, self.planes_left_out, self.statistics = [], [], None
        self.text_on_the_planes, self.is_far_in_frequency = "", False
        # {channel: what known_sources found}
        self._known_sources = {}
        self._listed_and_true = None
        # The pixels of the known sky that are not finite, the most of any channel.
        self._n_unknown = 0
        if not self._open_known_sky(img_xds) or not self._choose_images():
            return
        channels = self._channels_to_compare()
        self.limits = limits or self.limits_of_planes(channels)
        numbers = {}
        # {reason: channels}
        left_out = {}
        without_data = self.channels_without_data
        if without_data:
            has = "It has" if len(without_data) == 1 else "They have"
            left_out[f"{has} no data."] = without_data
        # The images of a single channel are made once for its numbers and for its fluxes, and
        # its sources are sought before they are in memory.
        only = channels[0] if len(channels) == 1 or self.axis != "frequency" else None
        for channel in channels:
            is_told = channel == only and self._tells_fluxes
            try:
                if is_told:
                    self.known_sources(channel)
                comparison = self.compare(channel)
            except ValueError as error:
                left_out.setdefault(str(error), []).append(channel)
                continue
            numbers[channel] = self._numbers(channel, comparison)
            if is_told:
                self.fluxes = self._fluxes_of(channel, comparison)
            del comparison  # before the images of the next channel are read
        for reason, channels in left_out.items():
            reason = reason.replace("known sky", "true sky")
            self.notes.append(f"Not compared: {self.channels_text(channels)}. {reason}")
        if not numbers:
            return
        if self._n_unknown:
            self.notes.append(_text_on_unknown_pixels(self._n_unknown))
        self.statistics = xr.concat(numbers.values(), self.axis).assign_coords(
            channel=(self.axis, list(numbers))
        )
        self.bright = self._bright_channels()
        self.errors = {
            channel: largest_errors(
                self.statistics.isel({self.axis: index}), channel, self.limits, bright
            )
            for index, (channel, bright) in enumerate(
                zip(numbers, self.bright, strict=True)
            )
        }
        self._choose_channels()
        self._note_flux_that_is_not_compared()
        on_errors = self.text_on_the_errors(self.brightest)
        if on_errors:
            self.notes.append(on_errors)

    @property
    def times_noise_of_weights(self):
        """That of the restored image
        (:attr:`~astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages.restored_times_noise_of_weights`),
        ``[n_channels, n_stokes]``."""
        return self.restored_times_noise_of_weights

    @property
    def noise_of_errors(self):
        """That of the images, or the one that was given, ``[n_channels, n_stokes]``."""
        return (
            super().noise_of_errors if self._given_noise is None else self._given_noise
        )

    def noise_of_restored(self, channel, stokes):
        """The :attr:`noise_of_errors` of a channel, the rms over the planes ``stokes``.

        Parameters
        ----------
        channel : int
        stokes : list of str
        """
        planes = [self.stokes.index(label) for label in stokes]
        return rms(self.noise_of_errors[channel, planes])

    @property
    def restored_name(self):
        """What the image is that is compared, in words."""
        made = "The restored image is the model with the beam plus the residual"
        return super().restored_name or made

    def _open_known_sky(self, img_xds):
        """Open the known sky, and check that it belongs to the image."""
        from astroviper.processing_functions.image_analysis.known_sky_comparison import (
            shared_pixels,
        )
        from astroviper.processing_functions.visibility_prediction.point_source_list import (
            data_group_of_point_sources,
            pixels_hold_point_sources,
        )

        try:
            known_sky_xds, frames = open_known_sky(self.known_sky_image, img_xds)
        except ValueError as error:
            self.notes.append(f"No comparison with the true sky: {error}")
            return False
        self.known_sky = known_sky_xds["SKY"].isel(time=0)
        self._known_sky_xds = known_sky_xds
        self.pixels_hold_integrals = bool(
            self.known_sky.attrs.get("pixels_hold_integrals", False)
        )
        self._group_of_sources = data_group_of_point_sources(known_sky_xds)
        # A known sky without a list has all its flux in the pixels.
        self._pixels_hold_the_sources = (
            self._group_of_sources is None
            or pixels_hold_point_sources(known_sky_xds, self._group_of_sources)
        )
        labels = [str(label) for label in known_sky_xds["polarization"].values]
        self.planes_left_out = [label for label in self.stokes if label not in labels]
        if self.planes_left_out:
            self._keep_planes([label for label in self.stokes if label in labels])
        if frames:
            self.notes.append(
                f"The centre of the true sky has the same numbers as that of the image, but "
                f"{frames}. They are taken for the same place; "
                "image_params['direction_reference'] names the frame of an image."
            )
        # The pixels that the two have in common, those of the image and those of the known
        # sky.
        self._shared_pixels = tuple(
            zip(
                shared_pixels(self.l, known_sky_xds["l"].values),
                shared_pixels(self.m, known_sky_xds["m"].values),
                strict=True,
            )
        )
        self._choose_planes_of_the_known_sky()
        return True

    def _choose_planes_of_the_known_sky(self):
        """Find the ``known_planes`` of each of the ``frequency_of_the_channels``: those
        inside of the channel, whose mean its image is, or else the nearest one."""
        from astroviper.distributed_applications.reports.figure_style import count_text
        from astroviper.processing_functions.imaging.utils.frequency_mapping import (
            calculate_frequency_boundaries,
        )

        known = np.asarray(self.known_sky["frequency"].values, np.float64)
        frequency = self.frequency_of_the_channels
        nearest = np.abs(known - frequency[:, None]).argmin(1)
        self.known_planes = [np.array([plane]) for plane in nearest]
        # An image with a single channel holds the data at its frequency alone.
        if len(frequency) > 1:
            ends = calculate_frequency_boundaries(frequency)
            for channel, centre in enumerate(frequency):
                lowest, highest = ends[str(float(centre))]
                inside = np.flatnonzero((known >= lowest) & (known <= highest))
                if len(inside) > 1:
                    self.known_planes[channel] = inside
        n_planes = [len(planes) for planes in self.known_planes]
        away = np.abs(known[nearest] - frequency)
        self.is_far_in_frequency = (
            max(n_planes) == 1 and (away / frequency).max() > _FAR_IN_FREQUENCY
        )
        if max(n_planes) > 1:
            inside = " to ".join(map(str, sorted({min(n_planes), max(n_planes)})))
            self.text_on_the_planes = (
                f"The true sky has {known.size} planes: a channel is compared with the mean "
                f"of those inside of it, {count_text(inside, 'planes')}."
            )
        elif away.max() > 1e-9 * frequency.max():
            what = "the image is" if len(frequency) == 1 else "each channel is"
            which = "the nearest one in frequency"
            if known.size == 1:
                which = "it"
                what = what.replace("each channel is", "all channels are")
            planes = (
                f"one plane, at {known[0] / 1e9:.6g} GHz"
                if known.size == 1
                else f"{known.size} planes"
            )
            self.text_on_the_planes = (
                f"The true sky has {planes}: {what} compared with {which}, up to "
                f"{away.max() / 1e6:.4g} MHz away."
            )

    def _channels_to_compare(self):
        """The channels with data, or :data:`MAX_COMPARED_CHANNELS` of them."""
        without_data = self.channels_without_data
        channels = [k for k in range(self.n_channels) if k not in without_data]
        n_compared = MAX_COMPARED_CHANNELS
        if len(channels) <= n_compared:
            return channels
        chosen = np.round(np.linspace(0, len(channels) - 1, n_compared)).astype(int)
        brightest = int(np.argmax(self._flux_of_the_known_sky(channels)))
        chosen[np.abs(chosen - brightest).argmin()] = brightest
        return [channels[index] for index in chosen]

    def _flux_of_the_known_sky(self, channels):
        """The flux of the first plane of the known sky on the image in Jy, without its
        sign if it can be negative, for some channels."""
        labels = [str(label) for label in self.known_sky["polarization"].values]
        stokes = self.stokes[self.first_plane]
        of_known_sky = self._shared_pixels[1]
        # Each chunk of the file is read once, and only its sum is kept.
        plane = self.known_sky.isel(
            polarization=labels.index(stokes), l=of_known_sky[0], m=of_known_sky[1]
        )
        plane = plane.where(np.isfinite(plane), 0.0)
        if self.first_is_signed:
            plane = np.abs(plane)
        flux = plane.sum(("l", "m"), dtype=np.float64).values
        flux = np.array([flux[self.known_planes[k]].mean() for k in channels])
        if not self._pixels_hold_the_sources:
            listed = (self.point_sources_at(channel, [stokes]) for channel in channels)
            flux = flux + [np.abs(sources.flux).sum() for sources in listed]
        return flux

    def _keep_planes(self, stokes):
        """Leave out all Stokes planes but some."""
        self.stokes = stokes
        for name in ("img_xds", "images", "noise", "noise_of_weights"):
            values = getattr(self, name)
            if values is not None:
                setattr(self, name, values.sel(polarization=stokes))

    @property
    def known_sky_text(self):
        """What the known sky with the beam is, in words."""
        if not self.is_apparent:
            return "The true sky is convolved with the restoring beam."
        return (
            "The true sky is multiplied by the primary beam and convolved with the "
            "restoring beam."
        )

    @property
    def is_apparent(self):
        """Whether the image is compared with the true sky times the primary beam."""
        return not self.corrected and "PRIMARY_BEAM" in self.images

    @property
    def lists_point_sources(self):
        """Whether the known sky lists its point sources with their exact places."""
        return self._group_of_sources is not None

    @property
    def flux_name(self):
        """What the fluxes of the known sky are, for the columns of the tables."""
        return "true flux times primary beam" if self.is_apparent else "true flux"

    @property
    def frequency_of_the_channels(self):
        """The frequencies (Hz) of the channels at which the known sky is taken."""
        return self.frequency

    @property
    def n_compared(self):
        """The number of the channels that were compared."""
        return self.statistics.sizes[self.axis]

    @property
    def is_sample(self):
        """Whether only :data:`MAX_COMPARED_CHANNELS` channels with data were compared."""
        n_with_data = self.n_channels - len(self.channels_without_data)
        return n_with_data > MAX_COMPARED_CHANNELS

    def _choose_images(self):
        """Choose the variables to compare."""
        names = [self.restored, "SKY_MODEL", "PRIMARY_BEAM"]
        if self.restored not in self.images:
            names.append("SKY_RESIDUAL")
        names = [name for name in names if name in self.images]
        missing = None
        if self.beams is None:
            missing = "the restoring beam was"
        elif (
            self.restored not in names
            and len({"SKY_MODEL", "SKY_RESIDUAL"} & set(names)) < 2
        ):
            missing = "neither a restored image nor the model and the residual were"
        if missing:
            self.notes.append(f"No comparison with the true sky: {missing} not kept.")
            return False
        if "PRIMARY_BEAM" not in names:
            self.notes.append(
                "The primary beam was not kept: the true sky is taken as it is, and "
                "compared with all pixels of the image."
            )
        if not self._with_model and self.restored in names:
            names = [name for name in names if name != "SKY_MODEL"]
        elif "SKY_MODEL" not in names:
            self.notes.append(
                "The model was not kept: its own error is not in the table."
            )
        elif self.corrected and "PRIMARY_BEAM" not in names:
            names.remove("SKY_MODEL")
            self.notes.append(
                "The error of the model alone is not in the table: the model is the sky "
                "times the primary beam, which was not kept."
            )
        self.images = self.images[[*names, self.beams]]
        return True

    def _planes_of_the_known_sky(self, frequency_index):
        """The planes of the known sky on its own pixels at one of the
        ``frequency_of_the_channels``, for reading only: in memory if they are small enough
        to be kept, else lazily opened."""
        chosen = self.known_planes[frequency_index]
        if len(chosen) > 1:
            planes = self.known_sky.isel(frequency=chosen)
            # One after the other: together they need the memory of all.
            total = planes.isel(frequency=0).astype(np.float64, copy=True).load()
            for index in range(1, len(chosen)):
                total += planes.isel(frequency=index).values
            return (total / len(chosen)).astype(planes.dtype)
        planes = self.known_sky.isel(frequency=int(chosen[0]))
        if not can_be_kept(planes):
            return planes
        return self._kept_planes(
            "KNOWN_SKY", self.known_sky, int(chosen[0]), "frequency"
        )

    def _pixels(self, channel, stokes=None, around=False):
        """An image with the pixels and Stokes planes of a channel, and with those around it
        whose flux the restoring beam brings into it if these are asked for and the known
        sky has them."""
        from astroviper.processing_functions.image_analysis.known_sky_comparison import (
            with_pixels_around,
        )

        images = self.images if stokes is None else self.images.sel(polarization=stokes)
        if not around:
            return images
        return with_pixels_around(
            images, self._known_sky_xds, float(self.beam(channel)[0])
        )

    def plane_of_the_known_sky(self, frequency_index, pixels, margin=None):
        """The known sky (Jy/pixel) at one of the ``frequency_of_the_channels``, without its
        listed point sources (:meth:`point_sources_at`).

        Parameters
        ----------
        frequency_index : int
        pixels : xarray.Dataset
            An image with the wanted pixels and Stokes planes.
        margin : float, optional
            As for
            :func:`~astroviper.processing_functions.image_analysis.known_sky_comparison.known_sky_on_image`.

        Raises
        ------
        ValueError
            If more than half of the pixels are not finite.
        """
        from astroviper.processing_functions.image_analysis.known_sky_comparison import (
            add_to_pixels,
            known_sky_on_image,
        )

        plane = known_sky_on_image(
            self._planes_of_the_known_sky(frequency_index), pixels, margin=margin
        )
        n_unknown = plane.attrs["n_unknown_pixels"]
        self._n_unknown = max(self._n_unknown, n_unknown)
        if n_unknown > 0.5 * plane.attrs["n_shared_pixels"]:
            raise ValueError(
                "More than half of the pixels of the known sky are not finite."
            )
        if self.lists_point_sources and self._pixels_hold_the_sources:
            point_sources = self.point_sources_at(frequency_index, pixels)
            add_to_pixels(plane.values, point_sources, -1.0)
        return plane

    def point_sources_at(self, frequency_index, pixels):
        """The listed point sources of the known sky at one of the
        ``frequency_of_the_channels``.

        Parameters
        ----------
        frequency_index : int
        pixels : xarray.Dataset
            An image: those that lie on it, in its Stokes planes.

        Returns
        -------
        KnownPointSources or None
            At their exact places
            (:class:`~astroviper.processing_functions.image_analysis.known_sky_comparison.KnownPointSources`);
            ``None`` for a known sky without a list.
        """
        from astroviper.processing_functions.image_analysis.known_sky_comparison import (
            known_point_sources,
            mean_of_the_point_sources,
        )

        if not self.lists_point_sources:
            return None
        return mean_of_the_point_sources(
            [
                known_point_sources(
                    self._known_sky_xds, (0, int(plane)), self._group_of_sources, pixels
                )
                for plane in self.known_planes[frequency_index]
            ]
        )

    def margin_of_unknown_pixels(self, channel):
        """The distance in pixels up to which a pixel of the known sky that is not finite
        spoils the comparison: one restoring beam.

        Parameters
        ----------
        channel : int
        """
        return float(self.beam(channel)[0]) / self.cell_size

    def known_sky_plane(self, channel, stokes=None, around=False):
        """What a channel of the image is compared with, before the convolution, without the
        listed point sources (:meth:`known_point_sources`).

        Parameters
        ----------
        channel : int
        stokes : list of str, optional
            Only these planes.
        around : bool, optional
            Also what lies so close beyond the edge of the image that the restoring beam
            brings it into the image, if the known sky goes beyond it. Default false.
        """
        return self.plane_of_the_known_sky(
            channel,
            self._pixels(channel, stokes, around),
            self.margin_of_unknown_pixels(channel),
        )

    def known_point_sources(self, channel, stokes=None, around=False):
        """The listed point sources with which a channel of the image is compared, or
        ``None``, as :meth:`point_sources_at` gives them.

        Parameters
        ----------
        channel : int
        stokes : list of str, optional
            Only these planes.
        around : bool, optional
            As for :meth:`known_sky_plane`.
        """
        return self.point_sources_at(channel, self._pixels(channel, stokes, around))

    def exact_places(self, channel, pixels):
        """The places of compact sources of the known sky.

        Parameters
        ----------
        channel : int
        pixels : numpy.ndarray of int, [n, 2]
            The brightest pixel ``(l, m)`` of each source.

        Returns
        -------
        numpy.ndarray, [n, 2]
            ``l`` and ``m`` in radians: of the brightest listed point source in the 3 by 3
            pixels about the pixel, or else of its centre.
        """
        places = np.stack([self.l[pixels[:, 0]], self.m[pixels[:, 1]]], axis=1)
        sources = self.known_point_sources(channel, [self.stokes[self.first_plane]])
        if sources is not None:
            flux = np.abs(sources.flux[0])
            for place, pixel in zip(places, pixels, strict=True):
                near = np.abs(sources.pixels - pixel).max(axis=1) <= 1
                if near.any():
                    place[:] = sources.places[np.argmax(np.where(near, flux, -1.0))]
        return places

    def compare(self, channel, stokes=None, **options):
        """The comparison of one channel, of all planes or of those in the list
        ``stokes``, from
        :func:`~astroviper.processing_functions.image_analysis.known_sky_comparison.compare_with_known_sky`,
        which takes the ``options``.

        Parameters
        ----------
        channel : int
        stokes : list of str, optional
        **options
        """
        from astroviper.processing_functions.image_analysis.known_sky_comparison import (
            compare_with_known_sky,
            known_point_sources,
        )

        images = self.images_of(channel)
        listed = None
        if self.max_listed_sources and "SKY_MODEL" in images:
            # The comparison takes them at their exact places.
            listed = known_point_sources(
                self.img_xds,
                (0, channel),
                "model",
                self._pixels(channel, stokes, around=True),
            )
            model = self.img_xds["SKY_MODEL"].isel(time=0, frequency=channel)
            images = images.assign(SKY_MODEL=model)
        pixels = self._compared_pixels
        return compare_with_known_sky(
            images if stokes is None else images.sel(polarization=stokes),
            self.known_sky_plane(channel, stokes, around=True),
            self.known_point_sources(channel, stokes, around=True),
            restored=self.restored,
            beam_fit_params=self.beams,
            primary_beam_corrected=self.corrected,
            primary_beam_limit=self.primary_beam_limit,
            turned_to_north=self.turned_to_north,
            pixels=None if pixels is None else pixels(channel),
            pixels_hold_integrals=self.pixels_hold_integrals,
            model_point_sources=listed,
            **self.fft,
            **options,
        )

    @property
    def _tells_fluxes(self):
        """Whether the report tells the :attr:`fluxes`."""
        return self._with_model

    def known_sources(self, channel):
        """The sources of the known sky in a channel, which are sought once.

        Parameters
        ----------
        channel : int

        Returns
        -------
        compact : numpy.ndarray of int, [n_source, 2]
            The pixels ``(l, m)`` of the brightest compact ones.
        extended : View or None
            That of the brightest extended one.
        """
        if channel not in self._known_sources:
            first = _first_plane_of_the_known_sky(self, channel)
            self._known_sources[channel] = (
                _compact_sources(self, first, channel),
                _extended_source(self, first, channel),
            )
        return self._known_sources[channel]

    @cached_property
    def fluxes(self):
        """The fluxes of the brightest extended source, if there is one, and of the whole
        image in the ``brightest`` channel, a list of :class:`RegionFluxes`."""
        # The sources are sought before the images of all planes are in memory.
        self.known_sources(self.brightest)
        return self._fluxes_of(self.brightest, self.compare(self.brightest))

    @property
    def listed_and_true(self):
        """The point sources that the sky model lists beside its pixels and the true ones in
        the ``brightest`` channel, a
        :class:`~astroviper.distributed_applications.imaging.reports_generation.point_source_report.ListedAndTrue`;
        ``None`` for a run without such a list."""
        if self.max_listed_sources:
            _ = self.fluxes  # They come from the same comparison of the images.
        return self._listed_and_true

    def _fluxes_of(self, channel, planes):
        """The :attr:`fluxes` from the comparison ``planes`` of a channel, which also gives
        :attr:`listed_and_true`."""
        if self.max_listed_sources:
            from astroviper.distributed_applications.imaging.reports_generation.point_source_report import (
                compare_listed_sources,
            )

            self._listed_and_true = compare_listed_sources(self, planes, channel)
        _, extended = self.known_sources(channel)
        whole = _region((slice(0, len(self.l)), slice(0, len(self.m))))
        fluxes = []
        if extended is not None:
            part = _without(planes.isel(extended.region), extended.brighter)
            fluxes.append(
                self.fluxes_of_a_region(
                    part, channel, extended.region, with_small_letter(extended.title)
                )
            )
        return [
            *fluxes,
            self.fluxes_of_a_region(planes, channel, whole, "the whole image"),
        ]

    def fluxes_of_a_region(self, part, channel, region, name=""):
        """The :class:`RegionFluxes` of a part of a channel.

        Parameters
        ----------
        part : xarray.Dataset
            The comparison of the part.
        channel : int
        region : dict
            Its pixels along ``l`` and ``m`` as slices.
        name : str, optional
        """
        known, restored = (
            np.array([self.flux_of(part, image, x, channel) for x in self.stokes])
            for image in ("KNOWN_SKY", "RESTORED")
        )
        noise = [
            self._noise_of_flux(channel, [label], region, part["COMPARED"])
            for label in self.stokes
        ]
        planes = list(self.stokes)
        return RegionFluxes(name, planes, known, restored, np.array(noise))

    def _noise_of_flux(self, channel, stokes, region, compared):
        """The noise in Jy of the flux in the ``compared`` pixels of a ``region``, for a
        residual whose noise is independent from beam to beam. A ``restoring_beam`` changes
        the noise and the beam of the residual, not its flux."""
        noise, beam = self.noise_of(channel, stokes), None
        if self.restored_noise is not None:
            beam = self.restored_noise.beam_of_residual(channel)
            of_restored = self.measured_noise_of_restored(channel, stokes)
            if of_restored > 0:
                of_residual = self.noise_of_residual(channel, stokes)
                noise = noise * (of_residual / of_restored)
        if np.ndim(noise):
            variance = float((noise.isel(region) ** 2).where(compared).sum())
        else:
            variance = noise**2 * int(compared.sum())
        return np.sqrt(variance * self.beams_in_a_pixel(channel, beam))

    def level_of_known_sky(self, channel):
        """The primary beam that multiplies the known sky in the comparison of a channel,
        or ``None``.

        Parameters
        ----------
        channel : int
        """
        if not self.is_apparent:
            return None
        return self.image_of("PRIMARY_BEAM", channel).isel(polarization=0).values

    def _numbers(self, channel, comparison):
        """The numbers of a channel for the table and the figure of all channels."""
        from astroviper.processing_functions.image_analysis.known_sky_comparison import (
            invented_flux,
            known_sky_error_statistics,
        )

        noise_of = partial(self.noise_of, channel)
        numbers = known_sky_error_statistics(comparison, noise_of, self.limits)
        if "MODEL_ERROR" in comparison:
            invented = invented_flux(
                comparison,
                self.image_of("SKY_MODEL", channel),
                partial(self.depth_of, channel),
                times_noise=CLEAR_TIMES_NOISE,
            )
            numbers = numbers.merge(
                invented.reindex(polarization=numbers["polarization"])
            )
        # In Jy: the beams of the channels are different.
        first = self.stokes[self.first_plane]
        numbers["FLUX"] = self.flux_of(comparison, "KNOWN_SKY", first, channel)
        numbers["PEAK"] = comparison["PEAK"]
        return numbers

    def flux_of(self, part, name, label, channel):
        """The flux of a plane of a comparison in Jy.

        Parameters
        ----------
        part : xarray.Dataset
            The comparison of a channel or of a part of it.
        name : str
            Of the variable in Jy/beam.
        label : str
            The Stokes plane.
        channel : int
        """
        plane = part[name].sel(polarization=label).values
        flux = np.sum(plane, where=part["COMPARED"].values, dtype=np.float64)
        return flux * self.beams_in_a_pixel(channel)

    def _bright_channels(self):
        """Which of the compared channels have a true sky that is brighter than the noise."""
        return self._bright_in(self.statistics)

    def _bright_in(self, statistics):
        """Apply the same brightness test to one channel or to the summary sample."""
        of_peak = ["I"] if "I" in self.stokes else self.stokes
        times_noise = statistics["KNOWN_SKY_TIMES_NOISE"].sel(polarization=of_peak)
        # A comparison with NaN, a noise that is not known, is false.
        return ~(times_noise.max("polarization").values < BRIGHT_TIMES_NOISE)

    def _choose_channels(self):
        """Choose the channels of the figures."""
        channels = self.statistics["channel"].values
        flux = np.full(self.n_channels, np.nan)
        flux[channels] = self.statistics["FLUX"].values
        self.brightest = self.worst = self.channel_with_the_most(flux)
        chosen = channels[self.bright] if self.bright.any() else channels
        worst = max(map(self._largest_error, chosen), key=lambda error: error.size)
        of_brightest = self._largest_error(self.brightest)
        if not worst.is_noise and worst.size > _MUCH_LARGER * of_brightest.size:
            self.worst = worst.channel
        self._note_faint_channels(channels[~self.bright])

    def _note_faint_channels(self, faint):
        """Tell which of the compared channels have no errors as parts of their peak."""
        if not len(faint):
            return
        # Those of a sample are no ranges of channels.
        which = (
            f"{len(faint)} of the {self.n_compared} compared channels"
            if self.is_sample
            else self.channels_text(faint)
        )
        self.notes.append(
            f"The true sky of {which} is fainter than {BRIGHT_TIMES_NOISE:g} times the "
            "noise: it has no errors as parts of a peak."
            + (
                " The largest error is sought in the other channels."
                if self.bright.any()
                else ""
            )
        )

    def _largest_error(self, channel):
        """The error of the Stokes planes of a channel with the largest multiple of the
        noise, a :class:`LargestError`."""
        errors = largest_errors(
            self._numbers_of(channel),
            channel,
            self.limits,
            self.is_bright(channel),
            "CLEAREST_ERROR",
        )
        return max(
            (errors[label] for label in self.stokes), key=lambda error: error.size
        )

    def _index_of(self, channel):
        """The place of a channel in the ``statistics``."""
        return self.statistics["channel"].values.tolist().index(channel)

    def is_bright(self, channel):
        """Whether a compared channel is one of the ``bright`` ones.

        Parameters
        ----------
        channel : int
        """
        return bool(self.bright[self._index_of(channel)])

    def _numbers_of(self, channel):
        """The ``statistics`` of a compared channel."""
        return self.statistics.isel({self.axis: self._index_of(channel)})

    def _pixel_of(self, place):
        """The pixel ``(l, m)`` at a ``place`` in radians."""
        return tuple(
            int(np.abs(axis - at).argmin())
            for axis, at in zip((self.l, self.m), place, strict=True)
        )

    def _channel_of_the_flux(self):
        """Which of the ``frequency_of_the_channels`` tells how much flux is compared."""
        return self.brightest

    def _note_sources_outside_of_the_beam(self):
        """Tell how many of the listed point sources have no primary beam: they are left
        out."""
        from astroviper.distributed_applications.reports.figure_style import count_text

        sources = self.known_point_sources(self.brightest)
        if sources is None or "PRIMARY_BEAM" not in self.images:
            return
        level = self.image_of("PRIMARY_BEAM", self.brightest).isel(polarization=0)
        level = level.transpose("l", "m").values[tuple(sources.pixels.T)]
        n_outside = np.count_nonzero(~(np.abs(level) > 0))
        if n_outside:
            lie = "lies" if n_outside == 1 else "lie"
            self.notes.append(
                f"{count_text(n_outside, 'listed point sources')} of the true sky {lie} "
                "outside of the primary beam, and in no image."
            )

    def _note_flux_that_is_not_compared(self):
        """Tell which part of the flux lies outside of the compared pixels."""
        from astroviper.distributed_applications.reports.figure_style import part_text

        self._note_sources_outside_of_the_beam()
        plane = self._planes_of_the_known_sky(self._channel_of_the_flux())
        labels = [str(label) for label in plane["polarization"].values]
        stokes = self.stokes[self.first_plane]
        if stokes not in labels or not self._pixels_hold_the_sources:
            return
        plane = plane.isel(polarization=labels.index(stokes)).transpose("l", "m").values

        def flux_of(values, where=True):
            if self.first_is_signed:
                values = np.abs(values)
            return float(np.sum(values, where=np.isfinite(values) & where, dtype=float))

        total = flux_of(plane)
        if not total:
            return
        of_image, of_known_sky = self._shared_pixels
        plane = plane[of_known_sky]
        inside = reached = flux_of(plane)
        if "PRIMARY_BEAM" in self.images:
            level = self.primary_beam(self.brightest).transpose("l", "m").values
            reached = flux_of(plane, level[of_image] > 0)
        # What lies around a part that was cut out of an image tells nothing about it.
        middle = np.hypot(self.l[len(self.l) // 2], self.m[len(self.m) // 2])
        outside = 1.0 - inside / total if middle < self.cell_size else 0.0
        for part, place in (
            (outside, "outside of the image"),
            (
                (inside - reached) / total,
                f"where the primary beam is below {self.primary_beam_limit:g}",
            ),
        ):
            if part > 1e-6:
                self.notes.append(
                    f"{part_text(part)} of the flux of the true sky lies {place} and "
                    "is not compared."
                )

    def why_not_compared(self, channel, part, brighter=None):
        """What the grey pixels of the figures of a part of a channel are.

        Parameters
        ----------
        channel : int
        part : xarray.Dataset
            The comparison of the part.
        brighter : numpy.ndarray of bool, optional
            Its pixels that were left out because of a brighter source.

        Returns
        -------
        str
            As ``"Grey: not compared, because the primary beam is below 0.2 or the true sky
            has no pixels there."``
        """
        compared = part["COMPARED"].transpose("l", "m").values
        restored = part["RESTORED"].transpose(..., "l", "m").values
        restored = restored.reshape(-1, *compared.shape)
        first = self._pixel_of([part[axis].values[0] for axis in "lm"])
        region = _region(
            slice(start, start + size)
            for start, size in zip(first, compared.shape, strict=True)
        )
        has_l, has_m = (
            np.isin(np.arange(pixels.start, pixels.stop), np.arange(size)[shared])
            for pixels, size, shared in zip(
                region.values(),
                (len(self.l), len(self.m)),
                self._shared_pixels[0],
                strict=True,
            )
        )
        reasons = {
            "the true sky has no pixels there": lambda rows: (
                ~(has_l[rows, None] & has_m)
            ),
            "the image has no value there": lambda rows: (
                ~np.isfinite(restored[:, rows]).all(axis=0)
            ),
        }
        if "PRIMARY_BEAM" in self.images:
            level = self.primary_beam(channel).isel(region).transpose("l", "m").values
            below = f"the primary beam is below {self.primary_beam_limit:g}"
            reasons = {below: lambda rows: ~(level[rows] > 0), **reasons}
        if self._compared_pixels is not None:
            shared = self._compared_pixels(channel)[tuple(region.values())]
            reasons["another run does not have the pixels"] = lambda rows: ~shared[rows]
        if brighter is not None:
            reasons["a brighter source lies there"] = lambda rows: brighter[rows]
        reasons["the true sky is not finite there"] = lambda rows: True
        # Some rows at a time, without copies of the images.
        found = set()
        for rows in blocks_of_rows(len(compared)):
            left_out = ~compared[rows]
            for reason, holds in reasons.items():
                if not left_out.any():
                    break
                explained = left_out & holds(rows)
                if explained.any():
                    found.add(reason)
                    left_out &= ~explained
        found = [reason for reason in reasons if reason in found]
        return f"Grey: not compared, because {' or '.join(found)}."


def _in_pixels(planes, point_sources):
    """The planes of a known sky with its listed point sources, or ``None``, in the nearest
    pixels. Changed in place."""
    from astroviper.processing_functions.image_analysis.known_sky_comparison import (
        add_to_pixels,
    )

    if point_sources is not None:
        add_to_pixels(planes.values, point_sources)
    return planes


def _text_on_unknown_pixels(n_unknown):
    """The note on pixels of the known sky that are not finite."""
    from astroviper.distributed_applications.reports.figure_style import count_text

    is_one = n_unknown == 1
    return (
        f"{count_text(n_unknown, 'pixels')} of the true sky {'is' if is_one else 'are'} "
        f"not finite. {'This pixel' if is_one else 'These pixels'} and all that are at "
        "most one restoring beam away are not compared."
    )


class View(NamedTuple):
    """A part of a channel that has figures of its own.

    ``name`` ends the names of its figures, ``title`` says what it shows, ``region`` holds
    its pixels along ``l`` and ``m`` as slices, and ``place`` is the pixel ``(l, m)`` of
    what it is about. The errors are parts of ``peak`` in Jy/beam if this is given, that of
    an extended source: the pixels ``brighter`` (bool) of the region, those about a brighter
    source, are left out then, and the largest error is sought at the pixels ``inside`` of
    the source. ``all_stokes`` asks for the second figure with all Stokes planes, and that of
    a compact source (``is_source``) tells the error at its place, not the largest one."""

    name: str
    title: str
    region: dict
    place: tuple = (0, 0)
    peak: float | None = None
    brighter: np.ndarray | None = None
    inside: np.ndarray | None = None
    all_stokes: bool = False
    is_source: bool = False


def add_known_sky_comparison(
    document, comparison, shortest_baseline=None, sources=None
):
    """The section that compares the restored image with the known sky.

    An image that is much wider than its beam also gets pictures of its brightest source,
    of its brightest extended source and of the place of the largest error; each image gets
    one of an extended source that is much fainter than its brightest pixel.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    comparison : KnownSkyComparison
    shortest_baseline : float, optional
        In metres, for a mark in the figure of the angular scales.
    sources : Sources, optional
        Those of the image in the channel with the most flux
        (:class:`~astroviper.distributed_applications.imaging.reports_generation.run_images.Sources`):
        the compact sources of the known sky get the same numbers.
    """
    from astroviper.distributed_applications.imaging.reports_generation.point_source_report import (
        add_errors_of_listed_sources,
    )

    document.section("Comparison with the true sky")
    if comparison.statistics is None:
        for note in comparison.notes:
            document.note(note)
        return
    document.text(_known_sky_summary(comparison))
    channels = list(dict.fromkeys([comparison.brightest, comparison.worst]))
    for channel in channels:
        planes, views, compact = compare_channel(comparison, channel)
        for view in views:
            if len(views) > 1 or len(channels) > 1:
                where = comparison.channel_text(channel)
                document.subsection(
                    view.title
                    if len(channels) == 1
                    else f"{sentence(where)}: {with_small_letter(view.title)}"
                )
            _add_view(document, comparison, planes, channel, view, views, compact)
        if channel == comparison.brightest:
            # In a large image the noise would hide the errors of the source.
            source = next((view for view in views if "extended" in view.name), views[0])
            _add_error_of_scales(
                document, comparison, planes, channel, source, shortest_baseline
            )
            numbers = _numbers_of_the_sources(comparison, channel, compact, sources)
            _add_source_fluxes(document, comparison, planes, channel, compact, numbers)
            if comparison.listed_and_true is not None:
                add_errors_of_listed_sources(document, comparison)
        del planes  # before the images of the next channel are read
    if comparison.axis == "taylor_term":
        from astroviper.distributed_applications.imaging.reports_generation.taylor_term_report import (
            add_known_taylor_terms,
        )

        add_known_taylor_terms(document, comparison, views, compact, numbers)
    else:
        _add_known_sky_channels(document, comparison)
    for note in comparison.notes:
        document.note(note)
    for note in notes_on_the_noise(comparison):
        document.note(note)


def notes_on_the_noise(comparison):
    """Which planes have another noise than the weights of the visibilities give, and what
    this means for the errors that are given as multiples of the noise.

    Parameters
    ----------
    comparison : KnownSkyComparison

    Returns
    -------
    list of str
        A note for each kind of plane.
    """
    return [
        f"{text} {meaning}"
        for text, meaning in (
            (
                comparison.text_on_much_noise(),
                "The errors are multiples of the noise that the weights give.",
            ),
            (
                comparison.text_on_little_noise(),
                "The errors are multiples of the measured noise, and look larger than "
                "those of the noise that the weights give.",
            ),
        )
        if text
    ]


def text_on_the_chosen_noise(comparison):
    """What the errors are multiples of
    (:attr:`KnownSkyComparison.noise_of_errors`), a sentence for the start of the comparison;
    ``""`` if they are given in per cent alone.

    Parameters
    ----------
    comparison : KnownSkyComparison
    """
    if comparison.is_without_noise:
        return (
            f"{comparison.text_without_noise} What is measured as the noise of the residual "
            "is what the deconvolution left, and the errors are given in per cent alone."
        )
    if not np.isfinite(comparison.noise_of_errors).any():
        return ""
    ratio = comparison.times_noise_of_weights
    if not np.isfinite(ratio).any():
        return "The noise is the one that is measured in the residual."
    text = (
        "The noise is the smaller one of two, that measured in the residual and that which "
        "the weights of the visibilities give: "
    )
    # What is within the uncertainty of a measured noise is the same.
    of_weights = ratio > 1.0 + _SAME_NOISE
    if not of_weights.any():
        return f"{text}here the measured one."
    planes = of_weights.any(axis=0)
    if of_weights[:, planes].all() and planes.all():
        return f"{text}here that of the weights."
    chosen = [
        label for label, chosen in zip(comparison.stokes, planes, strict=True) if chosen
    ]
    where = "" if of_weights[:, planes].all() else " of some channels"
    return (
        f"{text}here that of the weights for {planes_text(chosen)}{where}, else the measured "
        "one."
    )


def text_on_the_noise(comparison, channels, stokes):
    """As :func:`notes_on_the_noise`, in short for a figure.

    Parameters
    ----------
    comparison : KnownSkyComparison
    channels : sequence of int
        The channels, or Taylor terms, that the figure shows.
    stokes : list of str
        Its Stokes planes.

    Returns
    -------
    str
        ``""`` if the noise is that of the restored image and that of the weights.
    """
    from astroviper.distributed_applications.reports.figure_style import number_text

    if any(map(comparison.why_noise_is_unknown, channels)):
        return "The noise of the restored image is not known."
    stokes = list(dict.fromkeys(stokes))
    shown = np.ix_(channels, [comparison.stokes.index(label) for label in stokes])
    ratio, texts = comparison.times_noise_of_weights[shown], []
    if comparison.is_without_noise:
        return ""
    for is_told, meaning in (
        (comparison.has_much_noise, "the errors are multiples of that of the weights"),
        (comparison.has_little_noise, "multiples of it look too large"),
    ):
        is_told = is_told[shown]
        told = ratio[is_told]
        if len(told):
            planes = [
                label
                for label, is_plane in zip(stokes, is_told.any(axis=0), strict=True)
                if is_plane
            ]
            of_planes = (
                "" if len(planes) == len(stokes) else f" of {planes_text(planes)}"
            )
            ends = (number_text(end, 2) for end in (told.min(), told.max()))
            texts.append(
                f"The measured noise{of_planes} is {' to '.join(dict.fromkeys(ends))} times "
                f"that which the weights give: {meaning}."
            )
    return " ".join(texts)


class _ErrorsInWords(NamedTuple):
    """The :class:`PlaneErrors` ``of`` an image or of one of its Taylor terms, and in which
    channels they were sought (``where``), both to follow a name."""

    errors: PlaneErrors
    of: str = ""
    where: str = ""


def known_sky_errors(comparison):
    """The errors of the Stokes planes over the channels that are bright enough, or over all
    if none is, or those of each Taylor term.

    Parameters
    ----------
    comparison : KnownSkyComparison
        With ``statistics``.

    Returns
    -------
    list of _ErrorsInWords
        Those of the terms from 1 on are of the total intensity.
    """
    axis = comparison.axis
    statistics = comparison.statistics.sel(polarization=comparison.stokes)
    if axis == "taylor_term":
        first = comparison.stokes[comparison.first_plane]
        return [
            _ErrorsInWords(
                errors_over_channels(
                    statistics.isel({axis: [term]}).sel(
                        polarization=[first] if term else comparison.stokes
                    ),
                    comparison.limits,
                    comparison.bright[[term]],
                ),
                f" of Taylor term {term}" if comparison.n_channels > 1 else "",
            )
            for term in range(comparison.n_channels)
        ]
    errors = errors_over_channels(statistics, comparison.limits, comparison.bright)
    return [_ErrorsInWords(errors, where=where_text(comparison, comparison.bright))]


def where_text(comparison, bright):
    """Which channels of an image are compared, to follow what is told of them; ``""`` for
    all.

    Parameters
    ----------
    comparison : KnownSkyComparison
        With ``statistics``.
    bright : numpy.ndarray of bool, [n_compared]
        The channels whose errors are told. Without one these are all that are compared.
    """
    from astroviper.distributed_applications.reports.figure_style import count_text

    n_channels = comparison.n_channels
    n_empty = len(comparison.channels_without_data)
    if comparison.is_sample:
        n_channels = comparison.n_compared
        channels = count_text(n_channels, "compared channels")
    else:
        n_channels -= n_empty
        channels = count_text(n_channels, "channels") + " with data" * (n_empty > 0)
    n_bright = np.count_nonzero(bright)
    if 0 < n_bright < n_channels:
        return (
            f" (of the {n_bright} of {channels} whose true sky is brighter than "
            f"{times_noise_text(BRIGHT_TIMES_NOISE)})"
        )
    if n_channels == comparison.n_channels:
        return ""
    return f" (of the {channels})"


def _error_text(comparison, error):
    """A :class:`LargestError` with its place, and the channel of a cube."""
    text = f"{error.text}, {comparison.place_text(*error.place)}"
    if comparison.axis == "frequency" and comparison.n_channels > 1:
        text += comparison.in_channel(error.channel)
    return text


def _largest_text(comparison, found, with_place=True, name=""):
    """The largest errors of some planes in words, as ``"Stokes I 0.17 % of the peak =
    92 × the noise, 1.6 arcmin east of the centre; no error above 5.8 × the noise in Stokes
    Q and U; Stokes V has no error"``.

    Parameters
    ----------
    comparison : KnownSkyComparison
    found : _ErrorsInWords
    with_place : bool, optional
    name : str, optional
        What stands before the first plane with an error.
    """
    errors = found.errors
    has_channels = comparison.axis == "frequency" and comparison.n_channels > 1

    def text_of(error, text):
        if with_place:
            return _error_text(comparison, error)
        return f"{text} (channel {error.channel})" if has_channels else text

    texts, noise, zero = [], [], []
    for label, error, clearest in zip(
        errors.planes, errors.largest, errors.clearest, strict=True
    ):
        if error.is_zero or error.is_noise:
            (zero if error.is_zero else noise).append(label)
            continue
        text = _error_text(comparison, error) if with_place else error.text
        if clearest is not None:
            text = (
                f"{text_of(error, error.text)}, clearest "
                f"{text_of(clearest, clearest.text)}"
            )
        texts.append(f"{name}{plane_name(label)} {text}")
        name = ""
    if noise:
        limit = max(
            error.limit
            for label, error in zip(errors.planes, errors.largest, strict=True)
            if label in noise
        )
        planes = "" if len(noise) == len(errors.planes) else f" in {planes_text(noise)}"
        texts.append(f"{no_error_text(limit)}{planes}")
    if zero:
        has = "has" if len(zero) == 1 else "have"
        texts.append(f"{planes_text(zero)} {has} no error")
    if errors.is_faint:
        texts.insert(
            0, f"the true sky is fainter than {times_noise_text(BRIGHT_TIMES_NOISE)}"
        )
    return "; ".join(texts) + found.where


def known_sky_sentence(comparison):
    """The largest errors in one sentence; ``""`` if nothing was compared.

    Parameters
    ----------
    comparison : KnownSkyComparison
    """
    if comparison.statistics is None:
        return ""
    found, *_ = known_sky_errors(comparison)
    text = _largest_text(comparison, found, False, "largest error of ")
    return f"Against the true sky{found.of}: {text}."


def text_on_far_planes(comparison):
    """The sentence for the start of a report on a true sky whose planes are far away from
    the channels in frequency, else ``""``.

    Parameters
    ----------
    comparison : KnownSkyComparison
    """
    if comparison.statistics is None or not comparison.is_far_in_frequency:
        return ""
    return (
        f"{comparison.text_on_the_planes} The errors hold what the spectra of the sources "
        "change on this way."
    )


def text_on_the_fluxes(comparison):
    """The fluxes of the brightest extended source and of the whole image that are wrong, in
    words: the largest error of a pixel says nothing about them.

    Parameters
    ----------
    comparison : KnownSkyComparison

    Returns
    -------
    text : str
        ``""`` if none is, or if nothing was compared.
    is_problem : bool
        Whether one is so wrong that the text stands out at the start of the report.
    """
    if comparison.statistics is None:
        return "", False
    told = [fluxes for fluxes in comparison.fluxes if fluxes.text]
    if not told:
        return "", False
    where = ""
    if comparison.axis == "taylor_term" and comparison.n_channels > 1:
        where = " of Taylor term 0"
    elif comparison.n_channels > 1:
        where = comparison.in_channel(comparison.brightest)
    text = f"Fluxes{where} against the true sky: {'; '.join(x.text for x in told)}."
    return text, any(fluxes.is_very_wrong for fluxes in told)


def invented_flux_problem(comparison):
    """A sentence on the sources of the model that the true sky does not have; ``""``
    without one that holds more flux than :data:`BRIGHT_TIMES_NOISE` times the noise.

    Parameters
    ----------
    comparison : KnownSkyComparison
    """
    from astroviper.distributed_applications.reports.figure_style import brightness_text

    if comparison.statistics is None or "INVENTED_FLUX" not in comparison.statistics:
        return ""
    axis = comparison.axis
    numbers = comparison.statistics.sel(polarization=comparison.stokes)
    if axis == "taylor_term":  # the other terms can be negative
        numbers = numbers.isel({axis: slice(1)})
    numbers = numbers.transpose(axis, "polarization", ...)
    channels = numbers["channel"].values
    flux = numbers["INVENTED_FLUX"].values
    noise = np.array(
        [
            [comparison.noise_of_residual(channel, [x]) for x in comparison.stokes]
            for channel in channels
        ]
    )
    # A comparison with NaN, a noise that is not known, is false.
    is_much = flux > BRIGHT_TIMES_NOISE * noise
    if not is_much.any():
        return ""
    texts = []
    for index in np.flatnonzero(is_much.any(axis=0)):
        row = int(np.argmax(np.where(is_much[:, index], flux[:, index], 0.0)))
        text = f"{brightness_text(flux[row, index], 'Jy')} of "
        text += plane_name(comparison.stokes[index])
        in_all = numbers["FLUX_IN_THE_EMPTY_SKY"].values[row, index]
        if in_all > 1.05 * flux[row, index]:
            text += f" ({brightness_text(in_all, 'Jy')} in all the empty sky)"
        place = numbers["INVENTED_FLUX_PLACE"].values[row, index]
        text += f", the most at {comparison.place_text(*place)}"
        if comparison.n_channels > 1 and axis == "frequency":
            text += comparison.in_channel(int(channels[row]))
        texts.append(text)
    level = (
        f"{CLEAR_TIMES_NOISE:g} \N{MULTIPLICATION SIGN} {comparison.name_of_depth(0)}"
    )
    return (
        f"The model has sources that the true sky does not have: {'; '.join(texts)}. "
        f"Counted are its peaks above {level} where the true sky is fainter than this, as "
        "sums of absolute values."
    )


def known_sky_rows(comparison):
    """The errors against the known sky, for the table of
    :func:`~astroviper.distributed_applications.imaging.reports_generation.summary_report.add_summary`.

    Parameters
    ----------
    comparison : KnownSkyComparison
    """
    from astroviper.distributed_applications.imaging.reports_generation.point_source_report import (
        true_sky_rows,
    )

    if comparison.statistics is None:
        return [("Error of the image", "not compared")]
    rows = []
    has_channels = comparison.axis == "frequency" and comparison.n_channels > 1
    for found in known_sky_errors(comparison):
        text = _largest_text(comparison, found)
        rows.append((f"Largest error{found.of}", sentence(text)))
        if not has_channels:
            rows.append((f"Rms of F{found.of}", _rms_text(found.errors)))
    if has_channels:
        rows.append(_rms_of_a_cube(comparison))
    return [*rows, *true_sky_rows(comparison)]


def _rms_text(errors):
    """The rms of F beside the noise, ``""`` if they are no parts of a peak."""
    from astroviper.distributed_applications.reports.figure_style import part_text

    texts = []
    for label, value, noise in zip(
        errors.planes, errors.rms, errors.noise, strict=True
    ):
        if np.isfinite(value):
            beside = f" (noise {part_text(noise)})" if np.isfinite(noise) else ""
            texts.append(f"{label} {part_text(value)}{beside}")
    return f"{', '.join(texts)} of the peak" if texts else ""


def _rms_of_a_cube(comparison):
    """The row on the rms of F of a cube: that of the channel of the other numbers, and the
    median of all. Each is a part of the peak of its channel."""
    from astroviper.distributed_applications.reports.figure_style import part_text

    channel, bright = comparison.brightest, comparison.bright
    name = f"Rms of F, channel {channel}"
    if not comparison.is_bright(channel):
        return name, ""
    statistics = comparison.statistics.sel(polarization=comparison.stokes)
    index = statistics["channel"].values.tolist().index(channel)
    errors = errors_over_channels(
        statistics.isel({comparison.axis: [index]}), comparison.limits, bright[[index]]
    )
    text = _rms_text(errors)
    n_bright = np.count_nonzero(bright)
    if n_bright > 1:
        values = statistics["RMS_ERROR"].transpose(comparison.axis, "polarization")
        median = np.nanmedian(values.values[bright], axis=0)
        of_planes = [
            f"{label} {part_text(value)}"
            for label, value in zip(comparison.stokes, median, strict=True)
        ]
        text += (
            f"; median of the {n_bright} compared channels, each of its own peak: "
            f"{', '.join(of_planes)}"
        )
    return name, text


def _known_sky_summary(comparison):
    """What was compared, and the largest errors, in words."""
    name = file_name(comparison.known_sky_image)
    texts = [f"The restored image against the true sky {name}."]
    if comparison.is_sample:
        texts.append(
            f"{comparison.n_compared} of {comparison.n_channels} channels are compared, "
            "evenly spread over the band, among them the one with the most flux."
        )
    left_out = comparison.planes_left_out
    if left_out:
        are, planes = ("is", "plane") if len(left_out) == 1 else ("are", "planes")
        texts.append(
            f"This sky has no {planes_text(left_out)}: the {planes} of the image {are} not "
            "compared."
        )
    texts.append(comparison.text_on_the_planes)
    texts.append(f"{comparison.restored_name}. {comparison.known_sky_text}")
    if comparison.lists_point_sources:
        texts.append(
            "Each point source of the true sky has the beam at its exact place, not at the "
            "centre of a pixel."
        )
    if comparison.pixels_hold_integrals:
        texts.append(
            "The pixels of the true sky smooth its extended sources; this is taken out."
        )
    texts.append(
        "The error is F = "
        "(restored image \N{MINUS SIGN} true sky with the beam) / peak, with the "
        f"largest value of the true sky with the beam in {_peak_name(comparison)} as the "
        "peak."
    )
    if np.isfinite(comparison.noise_of_errors).any():
        texts.append(
            "The largest error is the largest |F| that is no peak of the noise at its "
            "place: towards the edge of the primary beam these peaks can be larger than "
            "all errors."
        )
    texts.append(text_on_the_chosen_noise(comparison))
    if any(
        np.isfinite(error.times_noise)
        for errors in comparison.errors.values()
        for error in errors.values()
    ):
        limits = [comparison.limits[label] for label in comparison.stokes]
        texts.append(
            f"What is not above {times_noise_text(max(limits))} can be a peak of the noise: "
            "in images of this size noise alone passes this limit somewhere with a chance "
            "of 1 %."
        )
    texts += [
        f"Largest error{found.of}: {_largest_text(comparison, found)}."
        for found in known_sky_errors(comparison)
    ]
    return " ".join(filter(None, texts))


def _peak_name(comparison):
    """The planes whose largest value is the peak of the errors."""
    name = "Stokes\N{NO-BREAK SPACE}I" if "I" in comparison.stokes else "all planes"
    if comparison.axis == "taylor_term" and comparison.n_channels > 1:
        name += " of Taylor term 0"
    return name


def compare_channel(comparison, channel):
    """Compare a channel of an image with the known sky, and choose its parts that get
    figures.

    Parameters
    ----------
    comparison : KnownSkyComparison
    channel : int
        One of those that could be compared.

    Returns
    -------
    planes : xarray.Dataset
        The comparison (:meth:`KnownSkyComparison.compare`).
    views : list of View
        The first one is the region with the emission.
    compact : numpy.ndarray of int, [n_source, 2]
        The pixels ``(l, m)`` of the brightest compact sources of the known sky.
    """
    # The sources are sought before the images of all planes are in memory.
    compact, extended = comparison.known_sources(channel)
    planes = comparison.compare(channel)
    return planes, _views(comparison, planes, channel, compact, extended), compact


def _views(comparison, planes, channel, compact, extended):
    """The parts of a channel that get figures, a list of :class:`View`: ``compact`` holds
    the pixels of its compact sources, and ``extended`` is the view of its brightest
    extended source or ``None``.

    The first one is the region with the emission; in a small image it also holds the place
    of the largest error. An image that is wider than :data:`MAX_BEAMS_IN_IMAGE` beams also
    gets, in the channel with the most flux, its brightest source and its brightest
    extended source, and in that with the largest error the place of this error. An
    extended source that is much fainter than the brightest pixel has a view in each image.
    """
    from astroviper.processing_functions.image_analysis.known_sky_comparison import (
        region_of_emission,
    )

    brightness = _largest_of_the_planes(planes)
    depth = comparison.depth_of(channel, comparison.stokes)
    if np.ndim(depth):
        depth = depth.transpose("l", "m").values
    # The smaller one of the two; that of the peak where the depth is not known.
    level = np.fmin(LEVEL_OF_EMISSION * brightness.max(), BRIGHT_TIMES_NOISE * depth)
    is_emission = brightness > level
    width = comparison.beam_width(channel) / comparison.cell_size
    most_pixels = MAX_BEAMS_IN_IMAGE * width
    shape = is_emission.shape
    error = _place_of_the_largest_error(comparison, channel)
    if error is not None and max(shape) <= most_pixels:
        is_emission[error] = True
    whole = _region((slice(0, shape[0]), slice(0, shape[1])))
    region = _region(region_of_emission(is_emission, width, level=0.5))
    if extended is not None:
        # Without a noise it may be fainter than what the region holds.
        region = {
            axis: slice(
                min(region[axis].start, extended.region[axis].start),
                max(region[axis].stop, extended.region[axis].stop),
            )
            for axis in region
        }
        if _n_pixels(region) > 0.5 * _n_pixels(whole):
            region = whole
    title = "The whole image" if region == whole else "The region with the emission"
    views = [View("", title, region, all_stokes=True)]
    is_wide = _length(region) > most_pixels
    if channel == comparison.brightest:
        source = np.unravel_index(int(brightness.argmax()), shape)
        has_view = extended is not None and (
            (is_wide and _n_pixels(extended.region) <= 0.5 * _n_pixels(region))
            or extended.peak < _PART_OF_A_FAINT_SOURCE * float(planes["PEAK"])
        )
        is_shown = has_view and _holds(extended.region, source)
        if is_wide and not (is_shown and _length(extended.region) <= most_pixels):
            views.append(brightest_source(comparison, source, compact, width))
        if has_view:
            views.append(extended)
    if error is not None and not any(
        _holds(view.region, error) for view in (views[1:] if is_wide else views)
    ):
        views.append(
            View(
                "_largest_error",
                "The region of the largest error",
                region_around(comparison, error, 0.5 * BEAMS_IN_ZOOM * width),
                error,
            )
        )
    return views


def _largest_of_the_planes(planes):
    """The largest value of the known sky with the beam in all planes at each pixel of a
    comparison, without its sign; 0 where it is not compared."""
    known_sky = planes["KNOWN_SKY"].transpose("polarization", "l", "m").values
    compared = planes["COMPARED"].values
    largest = np.zeros(compared.shape, known_sky.dtype)
    for row, is_compared in enumerate(compared):
        size = np.abs(known_sky[:, row]).max(axis=0)
        np.copyto(largest[row], size, where=is_compared)
    return largest


def _place_of_the_largest_error(comparison, channel):
    """The pixel ``(l, m)`` of the largest error of all planes of a channel, if it is that
    with the largest error of the image and if this is more than noise; else ``None``."""
    if channel != comparison.worst:
        return None
    error = comparison._largest_error(channel)
    if error.is_noise:
        return None
    return comparison._pixel_of(error.place)


def brightest_source(comparison, place, compact, width):
    """The view of the brightest pixel of a channel: of a few beams about a ``compact``
    source, wider about a spot in an extended one.

    Parameters
    ----------
    comparison : RunImages
    place : tuple of int
        The pixel ``(l, m)``.
    compact : numpy.ndarray of int, [n_source, 2]
        The pixels of the compact sources, if they are known.
    width : float
        Of the restoring beam in pixels.

    Returns
    -------
    View
    """
    distance = np.hypot(*(compact - np.asarray(place)).T)
    is_source = bool(np.any(distance <= 0.5 * width))
    beams = BEAMS_ABOUT_A_SOURCE if is_source else BEAMS_IN_ZOOM
    return View(
        "_brightest_source",
        f"The brightest {'source' if is_source else 'spot'}",
        region_around(comparison, place, 0.5 * beams * width),
        place,
        is_source=is_source,
    )


def faintest_source(comparison, channel, peak):
    """How bright a source of the known sky is at least, to be clearly above the noise.

    Parameters
    ----------
    comparison : KnownSkyComparison
    channel : int
    peak : float
        That of the known sky with the beam in Jy/beam, for an image whose noise is not
        known.

    Returns
    -------
    float or xarray.DataArray
        In Jy/beam: a number, or a plane for an image that is corrected for the primary beam.
    """
    stokes = [comparison.stokes[comparison.first_plane]]
    depth = comparison.depth_of(channel, stokes)
    if not np.isfinite(depth).any():
        return _LEVEL_OF_SOURCES * peak
    return BRIGHT_TIMES_NOISE * depth


class _FirstPlane(NamedTuple):
    """The first plane of the known sky in a channel, for the search of its sources: ``sky``
    in Jy/pixel and ``with_beam`` in Jy/beam, without the sign if it can be negative; the
    primary beam ``level`` that ``with_beam`` holds, or ``None``; the ``compared`` pixels.
    Each is ``[n_l, n_m]``. ``peak`` is that of the channel in Jy/beam."""

    sky: np.ndarray
    with_beam: np.ndarray
    level: np.ndarray | None
    compared: np.ndarray
    peak: float


def _first_plane_of_the_known_sky(comparison, channel):
    """The :class:`_FirstPlane` of a channel."""
    stokes = [comparison.stokes[comparison.first_plane]]
    planes = comparison.compare(channel, stokes)
    sky = _in_pixels(
        comparison.known_sky_plane(channel, stokes),
        comparison.known_point_sources(channel, stokes),
    )
    images = sky.values[0], planes["KNOWN_SKY"].values[0]
    if comparison.first_is_signed:
        images = map(np.abs, images)
    return _FirstPlane(
        *images,
        comparison.level_of_known_sky(channel),
        planes["COMPARED"].values,
        float(planes["PEAK"]),
    )


def _compact_sources(comparison, first, channel):
    """The pixels ``(l, m)`` of the brightest compact sources of the known sky,
    ``[n_source, 2]``, from its :class:`_FirstPlane`."""
    from astroviper.processing_functions.image_analysis.known_sky_comparison import (
        brightest_compact_sources,
    )

    faintest = faintest_source(comparison, channel, first.peak)
    if np.ndim(faintest):
        # No source where the image has no noise, and no value.
        faintest = faintest.transpose("l", "m").fillna(np.inf).values
    return brightest_compact_sources(
        first.sky,
        first.with_beam,
        first.compared,
        float(comparison.beam(channel)[0]) / comparison.cell_size,
        faintest,
        first.level,
        MAX_COMPARED_SOURCES,
    )


def _extended_source(comparison, first, channel):
    """The view of the brightest extended source of the known sky, or ``None``, from its
    :class:`_FirstPlane`. A compact source in it or beside it, such as the core of a galaxy,
    does not count for it."""
    from astroviper.processing_functions.image_analysis.known_sky_comparison import (
        brightest_extended_source,
        convolve_with_restoring_beam,
        without_compact_sources,
    )

    faintest = float(np.nanmin(faintest_source(comparison, channel, first.peak)))
    with_beam = first.with_beam
    extended = without_compact_sources(first.sky, with_beam, faintest, first.level)
    if extended is not None:
        (with_beam,) = convolve_with_restoring_beam(
            [extended],
            comparison.beam(channel),
            comparison.cell_size,
            comparison.pixels_hold_integrals,
            **comparison.fft,
        )
    found = brightest_extended_source(
        with_beam,
        first.compared,
        comparison.beam_width(channel) / comparison.cell_size,
        faintest,
    )
    if found is None:
        return None
    *pixels, peak = found
    return View(
        "_extended_source",
        "The brightest extended source",
        _region(pixels),
        tuple((axis.start + axis.stop) // 2 for axis in pixels),
        peak=peak,
        brighter=_about_a_brighter_source(
            comparison, first.with_beam[tuple(pixels)], channel, peak
        ),
        inside=np.abs(with_beam[tuple(pixels)]) > _INSIDE_OF_A_SOURCE * peak,
        all_stokes=True,
    )


def _about_a_brighter_source(comparison, known_sky, channel, peak):
    """The pixels ``(l, m)`` of a part of a channel that are at most one beam away from
    one where the known sky with the beam ``[n_l, n_m]`` is brighter than ``peak``. The
    errors of a brighter source would hide those of the source with this peak."""
    from astroviper.processing_functions.image_analysis.bright_sources import (
        pixels_near,
    )

    # The peak is that of one of these pixels but for the rounding, which a much brighter
    # source makes large.
    return pixels_near(
        np.abs(known_sky) > 1.01 * peak,
        comparison.beam_width(channel) / comparison.cell_size,
    )


def _numbers_of_the_sources(comparison, channel, compact, sources):
    """The numbers of the compact sources of the known sky: that of the ``sources`` of the
    image if one has its maximum at most one beam away, else the next free ones."""
    numbers, n_known = np.zeros(len(compact), dtype=int), 0
    if sources is not None:
        n_known = len(sources.places)
        width = comparison.beam_width(channel) / comparison.cell_size
        for number, place in enumerate(sources.places, start=1):
            distance = np.hypot(*(compact - place).T)
            distance[numbers > 0] = np.inf
            if len(distance) and distance.min() <= width:
                numbers[distance.argmin()] = number
    others = numbers == 0
    numbers[others] = np.arange(n_known + 1, n_known + 1 + np.count_nonzero(others))
    return numbers


def _region(pixels):
    """``{"l": slice, "m": slice}`` of two slices."""
    return dict(zip(("l", "m"), pixels, strict=True))


def _length(region):
    """The number of the pixels along the longer side of a region."""
    return max(axis.stop - axis.start for axis in region.values())


def _n_pixels(region):
    """The number of the pixels of a region."""
    return np.prod([axis.stop - axis.start for axis in region.values()])


def _holds(region, place):
    """Whether a pixel ``(l, m)`` lies in a region."""
    return all(
        axis.start <= pixel < axis.stop
        for axis, pixel in zip(region.values(), place, strict=True)
    )


def region_around(comparison, place, reach):
    """The part of an image about one of its pixels.

    Parameters
    ----------
    comparison : RunImages
    place : tuple of int
        The pixel ``(l, m)``.
    reach : float
        How many pixels it reaches from there along ``l`` and ``m``.

    Returns
    -------
    dict
        ``{"l": slice, "m": slice}``.
    """
    reach = int(np.ceil(reach))
    shape = (len(comparison.l), len(comparison.m))
    return _region(
        slice(max(0, int(pixel) - reach), min(size, int(pixel) + reach + 1))
        for pixel, size in zip(place, shape, strict=True)
    )


def _region_text(comparison, view):
    """What a view shows and its size in words, ``""`` for the whole image."""
    from astroviper.distributed_applications.reports.figure_style import (
        angle_unit,
        number_text,
    )

    size = [axis.stop - axis.start for axis in view.region.values()]
    if size == [len(comparison.l), len(comparison.m)]:
        return ""
    unit, factor = angle_unit(max(size) * comparison.cell_size)
    shown = " \N{MULTIPLICATION SIGN} ".join(
        number_text(n * comparison.cell_size * factor, 2) for n in size
    )
    return f"Shown is {with_small_letter(view.title)}, {shown} {unit}"


def with_small_letter(text):
    """``text`` with a small first letter.

    Parameters
    ----------
    text : str
    """
    return text[:1].lower() + text[1:]


_TEXT_ON_THE_INSIDE = (
    "in the source, where the true sky with the beam is above "
    f"{100.0 * _INSIDE_OF_A_SOURCE:g}\N{NO-BREAK SPACE}% of its peak"
)


class _Plate(NamedTuple):
    """What stands on the image of the error of a plane, and ``l`` and ``m`` of its circle
    or ``None``."""

    text: str
    place: tuple | None = None


def plates_of(errors, name="error", tells_noise=True):
    """What stands on the images of the errors of some planes.

    Parameters
    ----------
    errors : dict
        ``{plane: LargestError}``.
    name : str, optional
        What the errors are called.
    tells_noise : bool, optional
        Whether one that may be a peak of the noise is told as such, without its value.
        Default true.

    Returns
    -------
    dict
        ``{plane: _Plate}``.
    """
    from astroviper.distributed_applications.reports.figure_style import part_text

    plates = {}
    for plane, error in errors.items():
        if error.is_zero:
            # Two images that are the same have no place with the largest difference.
            plates[plane] = _Plate(f"no {name}")
            continue
        if error.is_noise and tells_noise:
            plates[plane] = _Plate(no_error_text(error.limit, name))
            continue
        in_noise = np.isfinite(error.times_noise)
        text = [f"= {times_noise_text(error.times_noise)}"] if in_noise else []
        if np.isfinite(error.part):
            text.insert(0, f"largest {name} {part_text(error.part)}")
        else:
            text = [f"largest {name} {times_noise_text(error.times_noise)}"]
        plates[plane] = _Plate("\n".join(text), error.place)
    return plates


def _plates_at_the_source(comparison, planes, channel, place):
    """The plates with the errors at the pixel ``(l, m)`` of a source, ``{plane:
    _Plate}``."""
    from astroviper.distributed_applications.reports.figure_style import part_text

    pixel = _region(place)
    (error,), _ = at_exact_places(comparison, planes, channel, place, ["ERROR"])
    stokes = [str(label) for label in planes["polarization"].values]
    error = dict(zip(stokes, error[:, 0], strict=True))
    groups = {label: [label] for label in stokes}
    if {"Q", "U"} <= set(stokes):
        groups[LINEAR_POLARIZATION] = ["Q", "U"]
    plates = {}
    for plane, labels in groups.items():
        values = [error[label] for label in labels]
        part = values[0] if len(labels) == 1 else np.hypot(*values)
        noise = comparison.noise_of(channel, labels)
        noise = float(noise.isel(pixel)) if np.ndim(noise) else noise
        sign = "+" if part > 0 and len(labels) == 1 else ""
        text = f"at the source {sign}{part_text(part)}"
        if noise > 0:
            times_noise = abs(part) * float(planes["PEAK"]) / noise
            text += f"\n= {times_noise_text(times_noise)}"
        plates[plane] = _Plate(text, (comparison.l[place[0]], comparison.m[place[1]]))
    return plates


def part_of_view(comparison, planes, channel, view):
    """The comparison of a channel in a view.

    Parameters
    ----------
    comparison : KnownSkyComparison
    planes : xarray.Dataset
        The comparison of the ``channel``, of all planes or of some.
    channel : int
    view : View

    Returns
    -------
    part : xarray.Dataset
        The comparison of its region, with the errors as parts of the peak of the view if
        it has one.
    numbers : xarray.Dataset
        Of this part, or of the source of the view, from
        :func:`~astroviper.processing_functions.image_analysis.known_sky_comparison.known_sky_error_statistics`.
    plates : dict
        What stands on the images of the errors, ``{plane: _Plate}``.
    beside : str
        A sentence on the errors beside the source of the view that are larger than those in
        it, ``""`` without any.
    """
    from astroviper.processing_functions.image_analysis.known_sky_comparison import (
        comparison_of_region,
        known_sky_error_statistics,
    )

    def noise_there(labels):
        noise = comparison.noise_of(channel, labels)
        return noise.isel(view.region) if np.ndim(noise) else noise

    if view.peak is None:
        part = planes.isel(view.region)
    else:
        part = _without(
            comparison_of_region(planes, view.region, view.peak), view.brighter
        )
    numbers = known_sky_error_statistics(part, noise_there, comparison.limits)
    if view.is_source:
        plates = _plates_at_the_source(comparison, planes, channel, view.place)
        return part, numbers, plates, ""
    has_peak = view.peak is not None or comparison.is_bright(channel)
    errors = largest_errors(numbers, channel, comparison.limits, has_peak)
    beside = ""
    if view.inside is not None:
        # The error of a neighbour, as a part of the peak of this source, is not its own.
        numbers = known_sky_error_statistics(
            _without(part, ~view.inside), noise_there, comparison.limits
        )
        everywhere = errors
        errors = largest_errors(numbers, channel, comparison.limits, has_peak)
        beside = _text_on_errors_beside(comparison, errors, everywhere)
    return part, numbers, plates_of(errors), beside


def _text_on_errors_beside(comparison, errors, everywhere):
    """A sentence on the largest errors ``everywhere`` in a region that are larger than the
    ``errors`` in its source, ``""`` without any."""
    texts = [
        f"{plane_name(label)} {error.text}"
        for label, error in everywhere.items()
        if label in comparison.stokes
        and not error.is_noise
        and (errors[label].is_noise or error.part > errors[label].part)
    ]
    if not texts:
        return ""
    are = "A larger error lies" if len(texts) == 1 else "Larger errors lie"
    return f"{are} beside the source: {and_text(texts)}."


def _without(part, pixels):
    """A comparison without some ``pixels`` ``(l, m)``."""
    compared = part["COMPARED"] & ~pixels
    errors = {
        name: part[name].where(compared)
        for name in ("ERROR", "MODEL_ERROR")
        if name in part
    }
    return part.assign(COMPARED=compared, **errors)


def _add_view(document, comparison, planes, channel, view, views, compact):
    """The figures of the known sky with the beam, the restored image and F in a part of
    a channel, and their numbers.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    comparison : KnownSkyComparison
    planes : xarray.Dataset
        The comparison of the ``channel``.
    channel : int
    view : View
    views : list of View
        All parts of the channel. The first one shows the places of the others.
    compact : numpy.ndarray, [n_source, 2]
        The pixels of the brightest compact sources, for circles in a wide image.
    """
    stokes = comparison.stokes
    subtitle = sentence(comparison.channel_text(channel))
    if comparison.brightest != comparison.worst:
        subtitle += (
            ", the channel with the most flux"
            if channel == comparison.brightest
            else ", the channel with the largest error"
        )
    subtitle += f". {comparison.restored_name}"
    if comparison.is_apparent:
        subtitle += "; the true sky is multiplied by the primary beam"

    is_whole = view is views[0]
    has_peak = view.peak is not None or comparison.is_bright(channel)
    part, numbers, plates, beside = part_of_view(comparison, planes, channel, view)
    texts, places = [], {}
    if is_whole:
        texts, places = _other_views(comparison, channel, views, compact)
    elif _region_text(comparison, view):
        texts = [f"{_region_text(comparison, view)}."]
    if view.inside is not None:
        texts = [f"The largest error is sought {_TEXT_ON_THE_INSIDE}.", beside, *texts]
    prefix = "true_sky_comparison"
    if channel != comparison.brightest:
        prefix += "_worst_channel"
    has_field = {"Q", "U"} <= set(stokes)
    first = [label for label in ("I",) if label in stokes] if has_field else stokes

    def add(shown, field, name):
        figure = _draw_known_sky(
            comparison,
            part,
            channel,
            view,
            f"{subtitle}.",
            shown,
            field,
            texts,
            plates,
            has_peak,
            **places,
        )
        document.figure(figure, f"{prefix}{view.name}{name}")

    add(first, has_field, "")
    if has_field and len(stokes) > 1 and view.all_stokes:
        add(stokes, False, "_stokes")
    if view.is_source:
        _add_table_of_the_source(document, comparison, planes, channel, view)
        return
    if is_whole:
        numbers = comparison._numbers_of(channel)
    _add_table_of_the_errors(
        document, comparison, numbers, float(part["PEAK"]), channel, view, has_peak
    )
    _add_table_of_the_fluxes(document, comparison, part, channel, view)


def _other_views(comparison, channel, views, compact):
    """What the first figure of a channel tells about the rest of the image.

    Returns
    -------
    texts : list of str
        Sentences for the explanation.
    places : dict
        ``marks`` at the places of the other views and ``circles`` at compact sources, for
        :func:`~astroviper.distributed_applications.reports.report_plots.plot_known_sky_comparison`.
    """
    view, *_ = views
    texts = []
    shown = _region_text(comparison, view)
    if shown:
        texts.append(f"{shown}.")
        errors = comparison.errors[channel]
        if all(errors[label].is_noise for label in comparison.stokes):
            limit = max(errors[label].limit for label in comparison.stokes)
            texts.append(f"There is {no_error_text(limit)} outside of it, either.")
        else:
            outside = [
                label
                for label in comparison.stokes
                if not (errors[label].is_noise or errors[label].is_zero)
                and not _holds(view.region, comparison._pixel_of(errors[label].place))
            ]
            for label in outside:
                texts.append(
                    f"The largest error of {plane_name(label)} lies outside of it: "
                    f"{_error_text(comparison, errors[label])}."
                )
    of_places, places = circles_of_views(comparison, channel, views, compact)
    return texts + of_places, places


def circles_of_views(comparison, channel, views, compact):
    """The circles in the first view of a channel: at the places of the other views, with
    letters, and at compact sources.

    Parameters
    ----------
    comparison : KnownSkyComparison
    channel : int
    views : list of View
    compact : numpy.ndarray, [n_source, 2]
        The pixels of the brightest compact sources.

    Returns
    -------
    texts, places
        As :func:`_other_views` returns them.
    """
    view, *others = views
    texts = []
    # The place of the largest error can lie outside of the region.
    inside = [other for other in others if _holds(view.region, other.place)]
    marks = [
        (comparison.l[other.place[0]], comparison.m[other.place[1]], letter)
        for letter, other in zip(_LETTERS, inside, strict=False)
    ]
    circled, circles = [], []
    width = comparison.beam_width(channel) / comparison.cell_size
    if _length(view.region) > MAX_BEAMS_IN_IMAGE * width:
        circled = [place for place in compact if _holds(view.region, place)]
        circled = circled[:MAX_CIRCLED_SOURCES]
        # A circle with a letter is enough.
        circles = [
            (comparison.l[place[0]], comparison.m[place[1]])
            for place in circled
            if all(
                np.hypot(*np.subtract(place, other.place)) > width for other in inside
            )
        ]
    if len(circled) > 1:
        texts.append(
            f"Circles: the {len(circled)} brightest compact sources of the true sky."
        )
    if marks:
        named = and_text(
            [
                f"{with_small_letter(other.title)} ({letter})"
                for letter, other in zip(_LETTERS, inside, strict=False)
            ]
        )
        one = len(marks) == 1
        texts.append(
            f"Circle{'' if one else 's'} with {'a letter' if one else 'letters'}: {named}, "
            f"with {'a figure of its own' if one else 'figures of their own'}."
        )
    return texts, {"marks": marks, "circles": circles}


def compared_plane(part, name, labels, factor=1.0):
    """A plane of a comparison times a number for a figure, or the length of the vector of
    two planes, without the pixels that are not compared.

    Parameters
    ----------
    part : xarray.Dataset
        From
        :func:`~astroviper.processing_functions.image_analysis.known_sky_comparison.compare_with_known_sky`,
        of one channel.
    name : str
        Of the variable.
    labels : list of str
        The Stokes plane, or two of them.
    factor : float, optional

    Returns
    -------
    CalculatedPlane
        It holds no copy of the planes
        (:class:`~astroviper.distributed_applications.reports.figure_style.CalculatedPlane`).
    """
    from astroviper.distributed_applications.reports.figure_style import CalculatedPlane

    compared = part["COMPARED"].values
    planes = [part[name].sel(polarization=label).values for label in labels]

    def calculate(rows):
        values = [plane[rows] for plane in planes]
        values = values[0] if len(values) == 1 else np.hypot(*values)
        return np.where(compared[rows], factor * values, np.nan)

    return CalculatedPlane(compared.shape, calculate)


def _draw_known_sky(
    comparison,
    part,
    channel,
    view,
    subtitle,
    stokes,
    has_field,
    texts,
    plates,
    has_peak,
    **places,
):
    """One figure of the comparison.

    Parameters
    ----------
    comparison : KnownSkyComparison
    part : xarray.Dataset
        The comparison of the ``channel`` in the region of the ``view``.
    channel : int
    view : View
    subtitle : str
    stokes : list of str
        The planes, a row for each.
    has_field : bool
        A last row with the linear polarization; Stokes I is then the total intensity.
    texts : list of str
        Sentences for the explanation.
    plates : dict
        ``{plane: _Plate}`` for the images of the errors.
    has_peak : bool
        Whether the errors are parts of the peak. False: the true sky is fainter than the
        noise, and the difference itself is drawn.
    **places
        ``marks`` and ``circles`` of
        :func:`~astroviper.distributed_applications.reports.report_plots.plot_known_sky_comparison`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    from astroviper.distributed_applications.reports.figure_style import (
        brightness_unit,
        number_text,
    )
    from astroviper.distributed_applications.reports.report_plots import (
        plot_known_sky_comparison,
    )

    peak = float(part["PEAK"])

    def images_of(labels):
        return {
            "known_sky": compared_plane(part, "KNOWN_SKY", labels),
            "restored": compared_plane(part, "RESTORED", labels),
            "error": compared_plane(part, "ERROR", labels, 1.0 if has_peak else peak),
        }

    def noise_of(labels):
        noise = comparison.noise_of(channel, labels)
        return noise.isel(view.region).values if np.ndim(noise) else noise

    def noise_and_scale(labels, noise):
        # The noise of a source without polarization does not look like a signal.
        of_colors = comparison.noise_of_colors(channel, labels)
        if of_colors["has_noise"]:
            of_colors["noise"] = smallest_value(noise)
        at_least = max(0.01 * peak, 10.0 * (of_colors["noise"] or 0.0))
        return {**of_colors, "at_least": at_least}

    names = {"I": "Total intensity"} if has_field else {}
    relative_noise = comparison.relative_noise(channel)
    if relative_noise is not None:
        relative_noise = relative_noise.isel(view.region).values
    rows = [
        {
            "name": names.get(label, plane_name(label)),
            **images_of([label]),
            "signed": label != "I",
            "stretch": "asinh",
            "note": plates[label].text,
            "circle": plates[label].place,
            "relative_noise": relative_noise,
            **noise_and_scale([label], noise_of([label])),
        }
        for label in stokes
    ]
    rows[0] |= comparison.rings(channel, stokes[0])
    if has_peak:
        factor, unit = brightness_unit(peak)
        explanation = [
            "F = (restored image \N{MINUS SIGN} true sky with the beam) / peak; the peak is "
            f"{_text_on_the_peak(comparison, view)}, {number_text(peak * factor, 3)} {unit}."
        ]
    else:
        explanation = [
            "The true sky is fainter than "
            f"{times_noise_text(BRIGHT_TIMES_NOISE)}: the last column is the difference "
            "(restored image \N{MINUS SIGN} true sky with the beam), not a part of the peak."
        ]
    if has_field:
        noise = noise_of(["Q", "U"])
        rows.append(
            {
                "name": "Linear polarization",
                **images_of(["Q", "U"]),
                "is_length": True,
                "stretch": "asinh",
                "note": plates[LINEAR_POLARIZATION].text,
                "circle": plates[LINEAR_POLARIZATION].place,
                "relative_noise": relative_noise,
                **noise_and_scale(["Q", "U"], noise),
                "electric_field": [
                    comparison.field_and_depth(
                        channel,
                        [compared_plane(part, name, [label]) for label in ("Q", "U")],
                        view.region,
                    )
                    for name in ("KNOWN_SKY", "RESTORED")
                ],
            }
        )
        what = "F" if has_peak else "the difference"
        explanation.append(
            f"Linear polarization: {what} is the length of the difference of the two "
            "vectors (Q, U)" + (", divided by the same peak." if has_peak else ".")
        )
        if not comparison.is_without_noise:
            explanation.append(TEXT_ON_THE_NOISE_OF_A_LENGTH)
    if any(row["circle"] is not None for row in rows):
        has_others = any(len(values) for values in places.values())
        explanation.append(
            f"Circle{' at the errors' if has_others else ''}: "
            + (
                "the source."
                if view.is_source
                else "the largest error"
                + (
                    " that is no peak of the noise."
                    if np.isfinite(comparison.noise_of_errors).any()
                    else "."
                )
            )
        )
    explanation.append(
        text_on_the_noise(
            comparison, [channel], [*stokes, *("QU" if has_field else "")]
        )
    )
    shown = [names.get(label, label).lower() if names else label for label in stokes]
    if has_field:
        shown.append("linear polarization")
    planes = and_text(shown)
    if not has_field and set(stokes) <= set("IQUV"):
        planes = f"Stokes {planes}"
    image = view.title if view.name else "The restored image"
    return plot_known_sky_comparison(
        rows,
        part["l"].values,
        part["m"].values,
        f"{image} against the true sky: {planes}",
        subtitle,
        " ".join(filter(None, [*explanation, *texts])),
        comparison.beam(channel),
        comparison.why_not_compared(channel, part, view.brighter),
        error_unit=None if has_peak else "Jy/beam",
        whole_frame=comparison.frame,
        **places,
    )


def _text_on_the_peak(comparison, view):
    """What the peak is that the errors of a view are divided by."""
    if view.peak is not None:
        return "the largest value of the true sky with the beam in this source"
    return (
        f"the largest value of the true sky with the beam in {_peak_name(comparison)}"
    )


def smallest_value(noise):
    """The smallest value of a noise; ``None`` if it is not known.

    Parameters
    ----------
    noise : float or array_like
    """
    smallest = float(np.nanmin(noise)) if np.isfinite(noise).any() else np.nan
    return smallest if np.isfinite(smallest) else None


def _add_error_of_scales(
    document, comparison, planes, channel, view, shortest_baseline
):
    """The figure of the error against the angular scale in the region of a view and as
    much around it."""
    from scipy.constants import speed_of_light

    from astroviper.distributed_applications.reports.report_plots import (
        plot_error_of_angular_scales,
    )

    region = {
        axis: slice(
            max(0, pixels.start - (pixels.stop - pixels.start) // 2),
            pixels.stop + (pixels.stop - pixels.start) // 2,
        )
        for axis, pixels in view.region.items()
    }
    part = planes.isel(region)
    if view.peak is not None:
        first = comparison.stokes[comparison.first_plane]
        known_sky = part["KNOWN_SKY"].sel(polarization=first).values
        part = _without(
            part, _about_a_brighter_source(comparison, known_sky, channel, view.peak)
        )
    curves, left_out, plane_of_noise = _errors_of_scales(comparison, part, channel)
    if not curves:
        document.note(
            "There is no figure of the error at each angular scale: over the pixels of this "
            "region together the noise is larger than the true sky at all scales, though "
            "single sources can be above it."
        )
        return
    if len(curves[0][1]) < 3:
        return
    explanation = (
        "Rms of the difference (restored image \N{MINUS SIGN} true sky with the beam) "
        "divided by the rms of the true sky with the beam, in rings of the uv plane; the "
        "angular scale is one over the distance from the centre of the uv plane in "
        "wavelengths."
    )
    if plane_of_noise:
        explanation += f" Dotted: the same for the noise, the residual of {plane_name(plane_of_noise)}."
    if left_out:
        explanation += " Left out: " + "; ".join(
            f"{planes_text(labels)}, whose true sky is {reason}"
            for reason, labels in left_out.items()
        )
        explanation += "."
    document.figure(
        plot_error_of_angular_scales(
            curves,
            "Error of the restored image at each angular scale"
            + (f": {with_small_letter(view.title)}" if view.name else ""),
            f"{sentence(comparison.channel_text(channel))}. {comparison.restored_name}.",
            explanation,
            comparison.beam(channel),
            shortest_baseline
            and shortest_baseline * comparison.frequency[channel] / speed_of_light,
        ),
        "true_sky_comparison_scales",
    )


def _errors_of_scales(comparison, part, channel):
    """The errors of a part of a channel at each angular scale.

    The noise is the residual of the plane where this is the smallest: it holds the least
    emission, mostly Stokes V, and the noise of all planes is the same.

    Parameters
    ----------
    comparison : KnownSkyComparison
    part : xarray.Dataset
        The comparison of the part.
    channel : int

    Returns
    -------
    curves : list of (str, numpy.ndarray, numpy.ndarray, numpy.ndarray or None)
        For
        :func:`~astroviper.distributed_applications.reports.report_plots.plot_error_of_angular_scales`.
    left_out : dict of {str: list of str}
        What the true sky of the planes is that are at no scale above the noise, and these
        planes.
    plane_of_noise : str
        The plane of the noise; ``""`` if it is not known, and for data without noise.
    """
    from astroviper.processing_functions.image_analysis.known_sky_comparison import (
        rms_at_angular_scales,
    )

    peak, compared = float(part["PEAK"]), part["COMPARED"].values

    def plane_of(name, label):
        return part[name].sel(polarization=label).values

    def at_scales(plane):
        return rms_at_angular_scales(
            np.where(compared, plane, 0.0),
            comparison.cell_size,
            0.8 * comparison.beam_width(channel),
            **comparison.fft,
        )

    def residual_of(label):
        return peak * (plane_of("ERROR", label) - plane_of("MODEL_ERROR", label))

    # One plane after the other: those of a large image need much memory.
    noise, plane_of_noise = 0.0, ""
    is_known = comparison.noise is not None and not comparison.is_without_noise
    if "MODEL_ERROR" in part and is_known:
        sizes = [rms(residual_of(label)) for label in comparison.stokes]
        if min(sizes) > 0:
            plane_of_noise = comparison.stokes[int(np.argmin(sizes))]
            _, noise = at_scales(residual_of(plane_of_noise))
    curves, left_out = [], {}
    for label in comparison.stokes:
        scale, known_sky = at_scales(plane_of("KNOWN_SKY", label))
        least = np.maximum(noise, 1e-6 * peak)
        if not np.any(known_sky > least):
            faint = "at no scale above the noise of the region"
            left_out.setdefault(faint if known_sky.any() else "0", []).append(label)
            continue
        _, error = at_scales(plane_of("RESTORED", label) - plane_of("KNOWN_SKY", label))
        curves.append(
            (
                label,
                scale,
                error / known_sky,
                noise / known_sky if plane_of_noise else None,
            )
        )
    return curves, left_out, plane_of_noise


def at_exact_places(comparison, planes, channel, pixels, names):
    """The fluxes of point sources at the exact places of compact sources in the images of a
    comparison.

    Parameters
    ----------
    comparison : KnownSkyComparison
    planes : xarray.Dataset
        The comparison of the ``channel``.
    channel : int
    pixels : numpy.ndarray of int, [n, 2]
        The brightest pixel ``(l, m)`` of each source.
    names : list of str
        The variables of ``planes``.

    Returns
    -------
    values : list of numpy.ndarray, [n_stokes, n]
        Of each variable, in the Stokes planes of ``planes``.
    places : numpy.ndarray, [n, 2]
        As :meth:`KnownSkyComparison.exact_places` gives them.
    """
    from astroviper.processing_functions.image_analysis.known_sky_comparison import (
        values_at_places,
    )

    places = comparison.exact_places(channel, np.reshape(pixels, (-1, 2)))
    values = [
        values_at_places(
            planes[name].values,
            places,
            comparison.l,
            comparison.m,
            comparison.beam(channel),
        )
        for name in names
    ]
    return values, places


def _add_source_fluxes(document, comparison, planes, channel, places, numbers):
    """The fluxes of the brightest compact sources of the known sky at their ``places``,
    the pixels of :func:`_compact_sources`, which have the ``numbers`` of
    :func:`_numbers_of_the_sources`."""
    import pandas as pd

    from astroviper.distributed_applications.reports.figure_style import (
        columns_in_one_unit,
        part_unit,
        sky_frame,
    )
    from astroviper.distributed_applications.reports.report_plots import (
        plot_source_fluxes,
    )

    if not len(places):
        return
    first = comparison.first_plane
    stokes = comparison.stokes[first]
    noise = comparison.noise_of(channel, [stokes])
    noise = (
        noise.values[tuple(places.T)] if np.ndim(noise) else np.full(len(places), noise)
    )
    values, places = at_exact_places(
        comparison, planes, channel, places, ["KNOWN_SKY", "RESTORED"]
    )
    true, measured = (of_planes[first] for of_planes in values)
    where = comparison.channel_text(channel)
    subtitle = f"{plane_name(stokes)}, {where}. {comparison.restored_name}."
    if len(places) >= 3:
        # Without its sign: the axes of the figure are logarithmic.
        sign = np.sign(true)
        document.figure(
            plot_source_fluxes(
                sign * true,
                sign * measured,
                noise,
                f"Fluxes of the {len(places)} brightest compact sources of the true sky",
                subtitle,
                "The flux of a compact source is that of a point source at its place with "
                "the brightness that the image has there: it holds everything that the beam "
                "holds."
                + (" Shown without its sign." if np.any(sign < 0) else "")
                + (
                    " The true flux is multiplied by the primary beam."
                    if comparison.is_apparent
                    else ""
                )
                + (
                    " Bars: noise of the image there."
                    if np.isfinite(noise).any()
                    else ""
                )
                + " Dashed: the true flux.",
            ),
            "true_sky_comparison_sources",
        )
    # The brightest ones in the order of their numbers.
    listed = np.argsort(numbers[:MAX_LISTED_SOURCES])
    frame = sky_frame(comparison.l, comparison.m)
    true, measured, noise = (values[listed] for values in (true, measured, noise))
    difference = measured - true
    of_true = np.where(np.abs(difference / true) < _ROUNDING, 0.0, difference / true)
    part_factor, part = part_unit(np.max(np.abs(of_true)))
    columns = {
        f"to the east ({frame.unit})": places[listed, 0] * frame.factor,
        f"to the north ({frame.unit})": places[listed, 1] * frame.factor,
        **columns_in_one_unit(
            {comparison.flux_name: true, "measured flux": measured}, "Jy"
        ),
        f"difference / true flux ({part})": part_factor * of_true,
    }
    if np.isfinite(noise).any():
        columns["difference / noise"] = difference / noise
    table = pd.DataFrame(columns, index=pd.Index(numbers[listed], name="source"))
    document.table(
        table,
        caption="The brightest compact sources of the true sky, with the numbers of the "
        "sources of the image: offsets from the centre of the image, and the flux of a point "
        "source there with the brightness of the true sky with the beam and with that of the "
        f"restored image. {subtitle}",
    )


def _add_table(document, columns, index, caption):
    """A table with a row for each plane, without the columns that have no value."""
    import pandas as pd

    columns = {
        name: values for name, values in columns.items() if np.isfinite(values).any()
    }
    table = pd.DataFrame(columns, index=pd.Index(index, name="plane"))
    document.table(table, caption=caption)


def _or_zero(values, noise):
    """The values of the true sky for a table: 0 for what is below a hundredth of the noise
    of all planes, such as the far edge of a source."""
    if not np.isfinite(noise).any():
        return values
    return np.where(np.abs(values) < 1e-2 * np.nanmax(noise), 0.0, values)


def _add_table_of_the_errors(
    document, comparison, numbers, peak, channel, view, has_peak
):
    """The errors of a view, a row for each plane.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    comparison : KnownSkyComparison
    numbers : xarray.Dataset
        From
        :func:`~astroviper.processing_functions.image_analysis.known_sky_comparison.known_sky_error_statistics`;
        of the whole image for the first view of a channel.
    peak : float
        In Jy/beam.
    channel : int
    view : View
    has_peak : bool
        Whether the errors are given as parts of the peak.
    """
    from astroviper.distributed_applications.reports.figure_style import (
        columns_in_one_unit,
        part_unit,
    )

    names = [str(name) for name in numbers["polarization"].values]

    def values_of(name):
        return numbers[name].transpose("polarization", ...).values

    noise = values_of("NOISE")
    columns = columns_in_one_unit(
        {
            "peak of the true sky with the beam": _or_zero(
                values_of("PEAK_KNOWN_SKY"), noise
            ),
            "peak of the restored image": values_of("PEAK_RESTORED"),
        }
    )
    columns["largest error / noise"] = values_of("LARGEST_ERROR_TIMES_NOISE")
    parts = {
        "largest error": values_of("LARGEST_ERROR"),
        "rms of F": values_of("RMS_ERROR"),
        _RMS_OF_THE_NOISE: noise / peak,
    }
    if "LARGEST_MODEL_ERROR" in numbers:
        largest = values_of("LARGEST_MODEL_ERROR")
        for name, values in (
            ("model alone, largest error", largest),
            ("model alone, rms error", values_of("RMS_MODEL_ERROR")),
        ):
            parts[name] = np.where(largest < _ROUNDING, 0.0, values)
    where = f"of {'this region' if view.name else 'the image'}"
    if view.inside is not None:
        where = _TEXT_ON_THE_INSIDE
    caption = f"Of all compared pixels {where}. "
    if has_peak:
        factor, unit = part_unit(float(numbers["LARGEST_ERROR"].max()))
        columns |= {
            f"{name} ({unit})": factor * values for name, values in parts.items()
        }
        caption += (
            f"The errors are parts of the peak, {_text_on_the_peak(comparison, view)}."
        )
        if np.isfinite(noise).any():
            caption += (
                " The largest error is the largest |F| that is no peak of the noise at its "
                "place, or without one the largest multiple of the noise."
            )
            if LINEAR_POLARIZATION in names:
                caption += f" {TEXT_ON_A_LENGTH}"
        if "LARGEST_MODEL_ERROR" in numbers:
            caption += (
                " The error of the model alone is (model \N{MINUS SIGN} true sky) with "
                "the beam / peak: the residual"
                f"{'' if comparison.is_without_noise else ' with its noise'} is left out."
            )
    else:
        caption += (
            f"The true sky is fainter than {times_noise_text(BRIGHT_TIMES_NOISE)}: there "
            "are no errors as parts of its peak."
        )
    _add_table(
        document,
        columns,
        names,
        f"{caption} {sentence(comparison.channel_text(channel))}.",
    )


def _add_table_of_the_fluxes(document, comparison, part, channel, view):
    """The fluxes of the region of a view, a row for each plane, and the angle of the
    linear polarization. ``part`` is the comparison there."""
    from astroviper.distributed_applications.reports.figure_style import (
        columns_in_one_unit,
        part_unit,
    )
    from astroviper.processing_functions.image_analysis.known_sky_comparison import (
        polarization_angle_error,
    )

    names = list(comparison.stokes)
    what = with_small_letter(view.title)
    fluxes_there = comparison.fluxes_of_a_region(part, channel, view.region, what)
    noise, of_true = fluxes_there.noise, fluxes_there.of_true
    angle = np.nan
    if {"Q", "U"} <= set(names) and comparison.noise is not None:
        level = comparison.noise_of(channel, ["Q", "U"])
        level = level.isel(view.region) if np.ndim(level) else level
        angle, _ = polarization_angle_error(part, level, BRIGHT_TIMES_NOISE)
        angle = np.degrees(float(angle))
    part_factor, part_name = part_unit(np.nanmax(np.abs(of_true), initial=0.0))
    fluxes = {
        comparison.flux_name: _or_zero(fluxes_there.known, noise),
        "flux in the restored image": fluxes_there.restored,
        "noise of the flux": noise,
    }
    columns = {
        **columns_in_one_unit(fluxes, "Jy"),
        "difference / noise": fluxes_there.times_noise,
        f"difference / true flux ({part_name})": part_factor * of_true,
    }
    caption = "Fluxes of the region that the figures show."
    if np.isfinite(noise).any():
        caption += (
            " The noise of a flux is that of the residual times the root of the number of "
            "its beams in the region."
        )
        if not fluxes_there.has_flux.all():
            caption += (
                " A flux below "
                f"{times_noise_text(CLEAR_TIMES_NOISE)} has no error in per cent."
            )
    if np.isfinite(angle):
        names.append(LINEAR_POLARIZATION)
        columns = {name: np.append(values, np.nan) for name, values in columns.items()}
        columns["rms error of the angle (degrees)"] = np.append(
            np.full(len(names) - 1, np.nan), angle
        )
        caption += (
            " The angle of the linear polarization is compared where the true sky is "
            f"brighter than {times_noise_text(BRIGHT_TIMES_NOISE)}."
        )
    _add_table(
        document,
        columns,
        names,
        f"{caption} {sentence(comparison.channel_text(channel))}.",
    )
    text = fluxes_there.text
    if text:
        causes = ""
        if " misses " in text:
            causes = (
                " The usual causes of missing flux: the deconvolution left it in the "
                "residual, or it lies in structures that are larger than the scale of the "
                "shortest baseline."
            )
        document.text(f"{sentence(text)}.{causes}")


def _add_table_of_the_source(document, comparison, planes, channel, view):
    """The flux of the compact source of a view in each plane, and its position."""
    from astroviper.distributed_applications.reports.figure_style import (
        columns_in_one_unit,
        part_unit,
    )

    pixel = _region(view.place)
    values, _ = at_exact_places(
        comparison, planes, channel, view.place, ["KNOWN_SKY", "RESTORED"]
    )
    known, restored = (of_planes[:, 0] for of_planes in values)
    noise = [comparison.noise_of(channel, [label]) for label in comparison.stokes]
    noise = np.array(
        [float(plane.isel(pixel)) if np.ndim(plane) else plane for plane in noise]
    )
    difference = restored - known
    has_flux = (known != 0) & ~(np.abs(known) < CLEAR_TIMES_NOISE * noise)
    of_true, in_noise = np.full((2, len(known)), np.nan)
    np.divide(difference, known, out=of_true, where=has_flux)
    np.divide(difference, noise, out=in_noise, where=noise > 0)
    fluxes = {comparison.flux_name: known, "measured flux": restored, "noise": noise}
    part_factor, part_name = part_unit(np.nanmax(np.abs(of_true), initial=0.0))
    caption = (
        f"The flux of {with_small_letter(view.title)}: the brightness at its place. "
        f"{_text_on_the_position(comparison, planes, channel, view)}"
        f"{sentence(comparison.channel_text(channel))}."
    )
    _add_table(
        document,
        {
            **columns_in_one_unit(fluxes, "Jy"),
            "difference / noise": in_noise,
            f"difference / true flux ({part_name})": part_factor * of_true,
        },
        comparison.stokes,
        caption,
    )


def _text_on_the_position(comparison, planes, channel, view):
    """How far the maximum of a source is from its true place, a sentence with a space at
    its end; ``""`` if it is not known."""
    from astroviper.distributed_applications.reports.figure_style import (
        angle_unit,
        number_text,
        offset_text,
        part_text,
    )
    from astroviper.processing_functions.image_analysis.bright_sources import (
        place_of_maximum,
    )

    label = comparison.stokes[comparison.first_plane]
    part = planes.sel(polarization=label).isel(view.region)
    known, restored = (part[name].values for name in ("KNOWN_SKY", "RESTORED"))
    place = tuple(
        pixel - axis.start
        for pixel, axis in zip(view.place, view.region.values(), strict=True)
    )
    if known[place] < 0:
        known, restored = -known, -restored
    pixels = [place_of_maximum(plane, place) for plane in (known, restored)]
    moved = pixels[1] - pixels[0]
    if not np.isfinite(moved).all():
        return ""
    moved *= [comparison.l[1] - comparison.l[0], comparison.m[1] - comparison.m[0]]
    width = comparison.beam_width(channel)
    away = offset_text(*moved)
    where = f"{away} of" if away else "at the place of"
    text = (
        f"Its maximum in the restored image is {where} the true one, "
        f"{part_text(np.hypot(*moved) / width)} of the beam."
    )
    noise = comparison.noise_of(channel, [label])
    noise = float(noise.isel(_region(view.place))) if np.ndim(noise) else noise
    if noise > 0:
        # Of an image whose noise is as smooth as the beam.
        reach = width * noise / (np.sqrt(8.0 * np.log(2.0)) * abs(known[place]))
        unit, factor = angle_unit(reach, beam=True)
        text += (
            f" The noise moves it by about {number_text(reach * factor, 2)} {unit} along "
            "each axis."
        )
    return f"{text} "


def _add_known_sky_channels(document, comparison):
    """The errors of all channels: a figure and a table of the largest ones, or for a few
    channels a table with a row for each plane, if one of them has no figures."""
    import pandas as pd

    from astroviper.distributed_applications.reports.figure_style import part_unit
    from astroviper.distributed_applications.reports.report_plots import (
        plot_known_sky_errors,
    )

    statistics = comparison.statistics.sel(polarization=comparison.stokes)
    channels = statistics["channel"].values
    if set(channels) <= {comparison.brightest, comparison.worst}:
        return
    statistics = statistics.transpose("frequency", "polarization", ...)
    bright = comparison.bright
    noise = statistics["NOISE"].values / statistics["PEAK"].values[:, np.newaxis]
    times_noise = statistics["LARGEST_ERROR_TIMES_NOISE"].values
    clearest = statistics["CLEAREST_ERROR_TIMES_NOISE"].values
    has_noise = np.isfinite(times_noise).any()
    faint = np.where(bright[:, None], 1.0, np.nan)
    parts = [
        faint * values
        for values in (
            statistics["LARGEST_ERROR"].values,
            statistics["RMS_ERROR"].values,
            noise,
        )
    ]
    if len(channels) <= MAX_CHANNELS_IN_TABLES:
        factor, unit = part_unit(np.nanmax(parts[0], initial=0.0))
        names = ("largest error", "rms of F", _RMS_OF_THE_NOISE)
        columns = {
            f"{name} ({unit})": factor * values.ravel()
            for name, values in zip(names, parts, strict=True)
        }
        if has_noise:
            columns = {"largest error / noise": times_noise.ravel(), **columns}
        document.table(
            pd.DataFrame(
                columns,
                index=pd.MultiIndex.from_product(
                    [channels, comparison.stokes], names=["channel", "Stokes"]
                ),
            ).dropna(axis="columns", how="all"),
            caption="The errors of each channel against the true sky, as parts of the "
            f"largest value of the channel in {_peak_name(comparison)}.",
        )
        return
    # The lines have a gap where a channel has no data, and go on between the channels of a
    # sample.
    shown = channels if comparison.is_sample else np.arange(comparison.n_channels)
    rows = np.searchsorted(shown, channels)
    drawn = np.full((4, len(shown), len(comparison.stokes)), np.nan)
    # The errors have the smaller one of two noises; both are drawn.
    ratio = comparison.times_noise_of_weights[channels]
    measured = parts[2] * np.fmax(ratio, 1.0)
    drawn[:, rows] = [*parts[:2], measured, measured / ratio]
    if has_noise:
        drawn[0, rows] = clearest
    shade = np.zeros(len(shown), dtype=bool)
    shade[rows[~bright]] = True
    limit = comparison.limits[comparison.stokes[0]]
    explanation = []
    if comparison.is_sample:
        explanation.append(
            f"The {len(channels)} of {comparison.n_channels} channels that are compared."
        )
    if has_noise:
        which = ""
        if np.isfinite(ratio).any():
            which = " The noise is the smaller one of the two that are drawn below."
        explanation.append(
            "Above: the largest multiple of the noise at its place that the difference "
            "(restored image \N{MINUS SIGN} true sky with the beam) reaches; dashed: "
            f"{times_noise_text(limit)}, below it a value may be a peak of the "
            f"noise.{which} Below: the rms of F, the difference divided by the peak"
        )
    else:
        explanation.append("F is the difference divided by the peak")
    explanation[-1] += (
        f". The peak is the largest value of each channel in {_peak_name(comparison)}: a "
        "channel with a faint true sky has a larger F for the same noise."
    )
    if shade.any():
        explanation.append(
            "Grey background: the true sky of the channel is fainter than "
            f"{times_noise_text(BRIGHT_TIMES_NOISE)}, and has no F."
        )
    if not comparison.is_sample:
        explanation.append(comparison.text_on_empty_channels)
    document.figure(
        plot_known_sky_errors(
            comparison.frequency[shown],
            comparison.stokes,
            *drawn[:3],
            "Error of each channel against the true sky",
            f"{comparison.restored_name}.",
            " ".join(filter(None, explanation)),
            noise_of_weights=drawn[3],
            clear_from=limit if has_noise else None,
            shade=shade if shade.any() else None,
        ),
        "true_sky_comparison_channels",
    )
    if not bright.any():
        return
    errors = errors_over_channels(statistics, comparison.limits, bright)
    largest = np.array([error.part for error in errors.largest])
    rms_of_f = parts[1][bright]
    factor, unit = part_unit(np.nanmax(largest))
    table = {
        "largest error / noise": [error.times_noise for error in errors.largest],
        "in channel": [error.channel for error in errors.largest],
        f"largest error ({unit})": factor * largest,
        f"median rms of F ({unit})": factor * np.median(rms_of_f, axis=0),
        f"largest rms of F ({unit})": factor * rms_of_f.max(axis=0),
    }
    if not has_noise:
        del table["largest error / noise"]
    if "LARGEST_MODEL_ERROR" in statistics:
        model = statistics["LARGEST_MODEL_ERROR"].values[bright]
        table[f"model alone, largest error ({unit})"] = factor * model.max(axis=0)
    which = (
        ""
        if bright.all()
        else f" whose true sky is brighter than {times_noise_text(BRIGHT_TIMES_NOISE)},"
    )
    document.table(
        pd.DataFrame(table, index=pd.Index(comparison.stokes, name="plane")),
        caption=f"The {np.count_nonzero(bright)} {'compared ' if comparison.is_sample else ''}"
        f"channels{which} against the true sky.",
    )
