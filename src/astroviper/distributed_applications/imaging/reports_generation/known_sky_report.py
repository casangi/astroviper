"""The section of a report that compares the images of a run with the known sky."""

from __future__ import annotations

import contextlib
from functools import cached_property, partial
from typing import NamedTuple

import numpy as np

from astroviper.distributed_applications.imaging.reports_generation.imaging_report import (
    MAX_CHANNELS_IN_TABLES,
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

# What the true sky holds counts from so many times the noise on: the region of the
# figures holds it, its sources are sought down to it, and the angle of the linear
# polarization is compared there. A channel whose true sky is nowhere so bright has no
# error in parts of its peak: it would only be the noise divided by the noise.
BRIGHT_TIMES_NOISE = 10.0
# The same without a noise, as parts of the peak: of the region of the figures, and of the
# sources. The region holds this much also if the noise is higher.
_LEVEL_OF_EMISSION = 0.01
_LEVEL_OF_SOURCES = 1e-3
# An image that is wider than so many beams gets pictures of its parts: so many beams
# about a compact source, and about another place.
MAX_BEAMS_IN_IMAGE = 80
BEAMS_ABOUT_A_SOURCE = 8
BEAMS_IN_ZOOM = 24
# An extended source whose peak is below this part of that of the image gets a picture in
# each image: its error as a part of the brightest source says nothing about it.
_PART_OF_A_FAINT_SOURCE = 0.1
# The names of these pictures in that of the whole region.
_LETTERS = "ABC"
# What is told of each pixel of a large image is found for so many rows at a time.
_ROWS_OF_A_BLOCK = 64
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
    """The largest error of a plane: the largest multiple of the noise at its place.

    ``part`` is its absolute value as a part of the peak, NaN if the true sky of the channel
    is fainter than :data:`BRIGHT_TIMES_NOISE` times the noise; ``times_noise`` is the
    multiple, NaN if the noise is not known; ``place`` holds ``l`` and ``m`` in radians."""

    part: float
    times_noise: float
    place: tuple
    channel: int

    @property
    def size(self):
        """What tells the larger one of two errors."""
        return self.part if np.isnan(self.times_noise) else self.times_noise

    @property
    def is_noise(self):
        """Whether it may be a peak of the noise."""
        return self.times_noise < CLEAR_TIMES_NOISE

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


_NO_ERROR = f"no error above {times_noise_text(CLEAR_TIMES_NOISE)}"


def _errors_of(numbers, channel, is_bright=True):
    """The largest error of each plane, ``{plane: LargestError}``.

    Parameters
    ----------
    numbers : xarray.Dataset
        Of one channel, from
        :func:`~astroviper.processing_functions.image_analysis.known_sky_comparison.known_sky_error_statistics`.
    channel : int
    is_bright : bool, optional
        Whether an error is told as a part of the peak.
    """
    names = [f"LARGEST_ERROR{end}" for end in ("", "_TIMES_NOISE", "_PLACE")]
    parts, times_noise, places = (
        numbers[name].transpose("polarization", ...).values for name in names
    )
    planes = [str(label) for label in numbers["polarization"].values]
    return {
        plane: LargestError(
            float(parts[index]) if is_bright else np.nan,
            float(times_noise[index]),
            tuple(places[index].tolist()),
            channel,
        )
        for index, plane in enumerate(planes)
    }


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
    noise, restored_noise, noise_model, noise_of_weights : optional
        As for the images.
    turned_to_north : bool, optional
        The run had beam models: it turned Q and U of its images to north at each pixel
        after it had restored them.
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
    bright : numpy.ndarray of bool, [n_compared]
        Which of these channels have a true sky that is brighter than
        :data:`BRIGHT_TIMES_NOISE` times the noise, or a noise that is not known.
    errors : dict
        ``{channel: {plane: LargestError}}``.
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
        turned_to_north=False,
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
        )
        self.known_sky_image = known_sky_image
        self.turned_to_north = turned_to_north
        self.fft = {
            "fft_backend": fft_backend,
            "processing_function_threads": processing_function_threads,
        }
        self.notes, self.planes_left_out, self.statistics = [], [], None
        # The pixels of the known sky that are not finite, the most of any channel.
        self._n_unknown = 0
        if not self._open_known_sky(img_xds) or not self._choose_images():
            return
        numbers = {}
        # {reason: channels}
        left_out = {}
        without_data = self.channels_without_data
        if without_data:
            has = "It has" if len(without_data) == 1 else "They have"
            left_out[f"{has} no data."] = without_data
        for channel in self._channels_to_compare():
            try:
                comparison = self.compare(channel)
            except ValueError as error:
                left_out.setdefault(str(error), []).append(channel)
                continue
            numbers[channel] = self._numbers(channel, comparison)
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
            channel: _errors_of(
                self.statistics.isel({self.axis: index}), channel, bright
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

    @cached_property
    def times_noise_of_weights(self):
        """The noise of the restored image divided by the one that the weights of the
        visibilities give it, as
        :attr:`~astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages.times_noise_of_weights`.

        A ``restoring_beam`` changes both. The factor of the calculated noise is the
        smallest one of the planes: emission that is left in a residual is smoother than
        the noise, and grows more.
        """
        ratio = super().times_noise_of_weights.copy()
        for channel in filter(self.has_own_noise, range(self.n_channels)):
            growth = np.array(
                [
                    self.noise_of_restored(channel, [label])
                    / self.noise_of_residual(channel, [label])
                    for label in self.stokes
                ]
            )
            ratio[channel] *= growth / np.nanmin(growth)
        return ratio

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
        known_frequency = np.asarray(self.known_sky["frequency"].values, np.float64)
        frequency = self.frequency_of_the_channels
        self.known_plane = np.abs(known_frequency - frequency[:, None]).argmin(1)
        distance = np.abs(known_frequency[self.known_plane] - frequency).max()
        if distance > 1e-9 * frequency.max():
            away = f"{distance / 1e6:.4g} MHz away"
            self.notes.append(
                f"The true sky has one plane, at {known_frequency[0] / 1e9:.6g} GHz: all "
                f"channels are compared with it, up to {away}."
                if known_frequency.size == 1
                else f"The true sky has {known_frequency.size} planes: each channel is "
                f"compared with the one that is nearest in frequency, at most {away}."
            )
        return True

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
        flux = plane.sum(("l", "m"), dtype=np.float64).values[
            self.known_plane[channels]
        ]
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
        if "SKY_MODEL" not in names:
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
        index = int(self.known_plane[frequency_index])
        planes = self.known_sky.isel(frequency=index)
        if not can_be_kept(planes):
            return planes
        return self._kept_planes("KNOWN_SKY", self.known_sky, index, "frequency")

    def plane_of_the_known_sky(self, frequency_index, stokes=None, margin=None):
        """The known sky (Jy/pixel) on the pixels of the image, at one of the
        ``frequency_of_the_channels``, without its listed point sources
        (:meth:`point_sources_at`).

        Parameters
        ----------
        frequency_index : int
        stokes : list of str, optional
            Only these planes.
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

        images = self.images if stokes is None else self.images.sel(polarization=stokes)
        plane = known_sky_on_image(
            self._planes_of_the_known_sky(frequency_index), images, margin=margin
        )
        n_unknown = plane.attrs["n_unknown_pixels"]
        self._n_unknown = max(self._n_unknown, n_unknown)
        if n_unknown > 0.5 * plane.attrs["n_shared_pixels"]:
            raise ValueError(
                "More than half of the pixels of the known sky are not finite."
            )
        if self.lists_point_sources and self._pixels_hold_the_sources:
            point_sources = self.point_sources_at(frequency_index, stokes)
            add_to_pixels(plane.values, point_sources, -1.0)
        return plane

    def point_sources_at(self, frequency_index, stokes=None):
        """The listed point sources of the known sky that lie on the image, at one of the
        ``frequency_of_the_channels``.

        Parameters
        ----------
        frequency_index : int
        stokes : list of str, optional
            Only these planes.

        Returns
        -------
        KnownPointSources or None
            At their exact places
            (:class:`~astroviper.processing_functions.image_analysis.known_sky_comparison.KnownPointSources`);
            ``None`` for a known sky without a list.
        """
        from astroviper.processing_functions.image_analysis.known_sky_comparison import (
            known_point_sources,
        )

        if not self.lists_point_sources:
            return None
        return known_point_sources(
            self._known_sky_xds,
            (0, int(self.known_plane[frequency_index])),
            self._group_of_sources,
            self.images if stokes is None else self.images.sel(polarization=stokes),
        )

    def margin_of_unknown_pixels(self, channel):
        """The distance in pixels up to which a pixel of the known sky that is not finite
        spoils the comparison: one restoring beam.

        Parameters
        ----------
        channel : int
        """
        return float(self.beam(channel)[0]) / self.cell_size

    def known_sky_plane(self, channel, stokes=None):
        """What a channel of the image is compared with, before the convolution, without the
        listed point sources (:meth:`known_point_sources`).

        Parameters
        ----------
        channel : int
        stokes : list of str, optional
            Only these planes.
        """
        return self.plane_of_the_known_sky(
            channel, stokes, self.margin_of_unknown_pixels(channel)
        )

    def known_point_sources(self, channel, stokes=None):
        """The listed point sources with which a channel of the image is compared, or
        ``None``, as :meth:`point_sources_at` gives them.

        Parameters
        ----------
        channel : int
        stokes : list of str, optional
            Only these planes.
        """
        return self.point_sources_at(channel, stokes)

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
        )

        images = self.images_of(channel)
        return compare_with_known_sky(
            images if stokes is None else images.sel(polarization=stokes),
            self.known_sky_plane(channel, stokes),
            self.known_point_sources(channel, stokes),
            restored=self.restored,
            beam_fit_params=self.beams,
            primary_beam_corrected=self.corrected,
            primary_beam_limit=self.primary_beam_limit,
            turned_to_north=self.turned_to_north,
            **self.fft,
            **options,
        )

    def _noise_of_flux(self, channel, stokes, region, compared):
        """The noise in Jy of the flux in the ``compared`` pixels of a ``region``, for a
        residual whose noise is independent from beam to beam. A ``restoring_beam`` changes
        the noise and the beam of the residual, not its flux."""
        noise, beam = self.noise_of(channel, stokes), None
        if self.restored_noise is not None:
            beam = self.restored_noise.beam_of_residual(channel)
            of_restored = self.noise_of_restored(channel, stokes)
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
        numbers = known_sky_error_statistics(comparison, noise_of)
        if "MODEL_ERROR" in comparison:
            invented = invented_flux(
                comparison,
                self.image_of("SKY_MODEL", channel),
                noise_of,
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
        of_peak = ["I"] if "I" in self.stokes else self.stokes
        times_noise = self.statistics["KNOWN_SKY_TIMES_NOISE"].sel(polarization=of_peak)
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
        if not worst.is_noise:
            self.worst = worst.channel
        faint = channels[~self.bright]
        if len(faint):
            # Those of a sample are no ranges of channels.
            which = (
                f"{len(faint)} of the {len(channels)} compared channels"
                if self.is_sample
                else self.channels_text(faint)
            )
            self.notes.append(
                f"The true sky of {which} is fainter than "
                f"{BRIGHT_TIMES_NOISE:g} times the noise: it has no errors as parts of a "
                "peak."
                + (
                    " The largest error is sought in the other channels."
                    if self.bright.any()
                    else ""
                )
            )

    def _largest_error(self, channel):
        """The largest one of the errors of the Stokes planes of a channel, a
        :class:`LargestError`."""
        errors = self.errors[channel]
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

    def _note_flux_that_is_not_compared(self):
        """Tell which part of the flux lies outside of the compared pixels."""
        from astroviper.distributed_applications.reports.figure_style import part_text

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
        if brighter is not None:
            reasons["a brighter source lies there"] = lambda rows: brighter[rows]
        reasons["the true sky is not finite there"] = lambda rows: True
        # Some rows at a time, without copies of the images.
        found = set()
        for start in range(0, len(compared), _ROWS_OF_A_BLOCK):
            rows = slice(start, start + _ROWS_OF_A_BLOCK)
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


class _View(NamedTuple):
    """A part of a channel that has figures of its own.

    ``name`` ends the names of its figures, ``title`` says what it shows, ``region`` holds
    its pixels along ``l`` and ``m`` as slices, and ``place`` is the pixel ``(l, m)`` of
    what it is about. The errors are parts of ``peak`` in Jy/beam if this is given; the
    pixels ``brighter`` (bool) of the region, those about a brighter source, are left out
    then. ``all_stokes`` asks for the second figure with all Stokes planes, and that of a
    compact source (``is_source``) tells the error at its place, not the largest one."""

    name: str
    title: str
    region: dict
    place: tuple = (0, 0)
    peak: float | None = None
    brighter: np.ndarray | None = None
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
    document.section("Comparison with the true sky")
    if comparison.statistics is None:
        for note in comparison.notes:
            document.note(note)
        return
    document.text(_known_sky_summary(comparison))
    channels = list(dict.fromkeys([comparison.brightest, comparison.worst]))
    for channel in channels:
        # The sources are sought before the images of all planes are in memory.
        first = _first_plane_of_the_known_sky(comparison, channel)
        compact = _compact_sources(comparison, first, channel)
        extended = _extended_source(comparison, first, channel)
        del first
        planes = comparison.compare(channel)
        views = _views(comparison, planes, channel, compact, extended)
        for view in views:
            if len(views) > 1 or len(channels) > 1:
                where = comparison.channel_text(channel)
                document.subsection(
                    view.title
                    if len(channels) == 1
                    else f"{sentence(where)}: {_lower(view.title)}"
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
    much_noise = comparison.text_on_much_noise()
    if much_noise:
        document.note(f"{much_noise} The errors as multiples of it look smaller.")


class _Errors(NamedTuple):
    """The errors of some Stokes planes.

    ``of`` says of which Taylor term they are, ``where`` in which channels they were sought,
    both to follow a name. ``largest`` holds a :class:`LargestError` for each of the
    ``stokes``, and ``rms`` and ``noise`` are parts of the peak, NaN if the true sky is
    fainter than the noise."""

    of: str
    where: str
    stokes: list
    largest: list
    rms: np.ndarray
    noise: np.ndarray

    @property
    def is_faint(self):
        """Whether the true sky is fainter than the noise."""
        return all(np.isnan(error.part) for error in self.largest)


def known_sky_errors(comparison):
    """The errors over the channels that are bright enough, or over all if none is, or
    those of each Taylor term.

    Parameters
    ----------
    comparison : KnownSkyComparison
        With ``statistics``.

    Returns
    -------
    list of _Errors
        Those of the terms from 1 on are of the total intensity.
    """
    axis = comparison.axis
    statistics = comparison.statistics.sel(polarization=comparison.stokes)
    statistics = statistics.transpose(axis, "polarization", ...)
    channels = statistics["channel"].values.tolist()
    bright = np.where(comparison.bright[:, None], 1.0, np.nan)
    rms_of_f = bright * statistics["RMS_ERROR"].values
    noise = bright * statistics["NOISE"].values / statistics["PEAK"].values[:, None]
    if axis == "taylor_term":
        first = comparison.first_plane
        chosen = [
            [first] if term else range(len(comparison.stokes)) for term in channels
        ]
        return [
            _Errors(
                f" of Taylor term {term}" if comparison.n_channels > 1 else "",
                "",
                [comparison.stokes[index] for index in planes],
                [comparison.errors[term][comparison.stokes[k]] for k in planes],
                rms_of_f[row, planes],
                noise[row, planes],
            )
            for row, (term, planes) in enumerate(zip(channels, chosen, strict=True))
        ]
    where, n_bright = "", np.count_nonzero(comparison.bright)
    n_channels, kind = comparison.n_channels, "channels"
    if comparison.is_sample:
        where = f" (in {comparison.n_compared} of {n_channels} channels)"
        n_channels, kind = comparison.n_compared, "compared channels"
    if n_bright:
        channels = [
            k for k, chosen in zip(channels, comparison.bright, strict=True) if chosen
        ]
        if n_bright < n_channels:
            where = (
                f" (of the {n_bright} of {n_channels} {kind} whose true sky is brighter "
                f"than {times_noise_text(BRIGHT_TIMES_NOISE)})"
            )
    return [
        _Errors(
            "",
            where,
            comparison.stokes,
            [
                max(
                    (comparison.errors[channel][label] for channel in channels),
                    key=lambda error: error.size,
                )
                for label in comparison.stokes
            ],
            *(
                np.sqrt(np.mean(values[comparison.bright] ** 2, axis=0))
                if n_bright
                else values[0]
                for values in (rms_of_f, noise)
            ),
        )
    ]


def _error_text(comparison, error):
    """A :class:`LargestError` with its place, and the channel of a cube."""
    from astroviper.distributed_applications.reports.figure_style import place_text

    text = f"{error.text}, {place_text(*error.place)}"
    if comparison.axis == "frequency" and comparison.n_channels > 1:
        text += comparison.in_channel(error.channel)
    return text


def _largest_text(comparison, errors, with_place=True):
    """The largest errors of some planes in words, as ``"Stokes I 0.17 % of the peak =
    92 × the noise, 1.6 arcmin east of the centre; no error above 5 × the noise in Stokes Q
    and U"``."""
    texts, noise = [], []
    for label, error in zip(errors.stokes, errors.largest, strict=True):
        if error.is_noise:
            noise.append(label)
            continue
        text = _error_text(comparison, error) if with_place else error.text
        texts.append(f"{plane_name(label)} {text}")
    if noise:
        planes = "" if len(noise) == len(errors.stokes) else f" in {planes_text(noise)}"
        texts.append(f"{_NO_ERROR}{planes}")
    if errors.is_faint:
        texts.insert(
            0, f"the true sky is fainter than {times_noise_text(BRIGHT_TIMES_NOISE)}"
        )
    return "; ".join(texts) + errors.where


def known_sky_sentence(comparison):
    """The largest errors in one sentence; ``""`` if nothing was compared.

    Parameters
    ----------
    comparison : KnownSkyComparison
    """
    if comparison.statistics is None:
        return ""
    errors, *_ = known_sky_errors(comparison)
    text = _largest_text(comparison, errors, with_place=False)
    if not text.startswith(_NO_ERROR):
        text = f"largest error of {text}"
    return f"Against the true sky{errors.of}: {text}."


def invented_flux_problem(comparison):
    """A sentence on the sources of the model that the true sky does not have; ``""``
    without one that holds more flux than :data:`BRIGHT_TIMES_NOISE` times the noise.

    Parameters
    ----------
    comparison : KnownSkyComparison
    """
    from astroviper.distributed_applications.reports.figure_style import (
        brightness_text,
        place_text,
    )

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
        place = numbers["INVENTED_FLUX_PLACE"].values[row, index]
        text = (
            f"{brightness_text(flux[row, index], 'Jy')} of "
            f"{plane_name(comparison.stokes[index])}, the most at {place_text(*place)}"
        )
        if comparison.n_channels > 1 and axis == "frequency":
            text += comparison.in_channel(int(channels[row]))
        texts.append(text)
    return f"The model has flux where the true sky is empty: {'; '.join(texts)}."


def known_sky_rows(comparison):
    """The errors against the known sky, for the table of
    :func:`~astroviper.distributed_applications.imaging.reports_generation.summary_report.add_summary`.

    Parameters
    ----------
    comparison : KnownSkyComparison
    """
    if comparison.statistics is None:
        return [("Error of the image", "not compared")]
    rows = []
    for errors in known_sky_errors(comparison):
        text = _largest_text(comparison, errors)
        rows.append((f"Largest error{errors.of}", sentence(text)))
        rows.append((f"Rms of F{errors.of}", _rms_text(errors)))
    return rows


def _rms_text(errors):
    """The rms of F beside the noise, ``""`` if they are no parts of a peak."""
    from astroviper.distributed_applications.reports.figure_style import part_text

    texts = []
    for label, value, noise in zip(
        errors.stokes, errors.rms, errors.noise, strict=True
    ):
        if np.isfinite(value):
            beside = f" (noise {part_text(noise)})" if np.isfinite(noise) else ""
            texts.append(f"{label} {part_text(value)}{beside}")
    return f"{', '.join(texts)} of the peak" if texts else ""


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
    texts.append(f"{comparison.restored_name}. {comparison.known_sky_text}")
    if comparison.lists_point_sources:
        texts.append(
            "Each of its point sources has the beam at its exact place, not at the centre "
            "of a pixel."
        )
    texts.append(
        "The error is F = "
        "(restored image \N{MINUS SIGN} true sky with the beam) / peak, with the "
        f"largest value of the true sky with the beam in {_peak_name(comparison)} as the "
        "peak. The largest error is that with the largest multiple of the noise at its "
        "place: a peak of the noise at the edge of the primary beam is no error."
    )
    texts += [
        f"Largest error{errors.of}: {_largest_text(comparison, errors)}."
        for errors in known_sky_errors(comparison)
    ]
    return " ".join(texts)


def _peak_name(comparison):
    """The planes whose largest value is the peak of the errors."""
    name = "Stokes\N{NO-BREAK SPACE}I" if "I" in comparison.stokes else "all planes"
    if comparison.axis == "taylor_term" and comparison.n_channels > 1:
        name += " of Taylor term 0"
    return name


def _views(comparison, planes, channel, compact, extended):
    """The parts of a channel that get figures, a list of :class:`_View`: ``compact`` holds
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
    noise = comparison.noise_of(channel, comparison.stokes)
    if np.ndim(noise):
        noise = noise.transpose("l", "m").values
    # The smaller one of the two; that of the peak where the noise is not known.
    level = np.fmin(_LEVEL_OF_EMISSION * brightness.max(), BRIGHT_TIMES_NOISE * noise)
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
    views = [_View("", title, region, all_stokes=True)]
    is_wide = _length(region) > most_pixels
    if channel == comparison.brightest:
        source = np.unravel_index(int(brightness.argmax()), shape)
        has_view = extended is not None and (
            (is_wide and _n_pixels(extended.region) <= 0.5 * _n_pixels(region))
            or extended.peak < _PART_OF_A_FAINT_SOURCE * float(planes["PEAK"])
        )
        is_shown = has_view and _holds(extended.region, source)
        if is_wide and not (is_shown and _length(extended.region) <= most_pixels):
            views.append(_brightest_source(comparison, source, compact, width))
        if has_view:
            views.append(extended)
    if error is not None and not any(
        _holds(view.region, error) for view in (views[1:] if is_wide else views)
    ):
        views.append(
            _View(
                "_largest_error",
                "The region of the largest error",
                _region_around(comparison, error, 0.5 * BEAMS_IN_ZOOM * width),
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
    error = comparison._largest_error(channel)
    if channel != comparison.worst or error.is_noise:
        return None
    return comparison._pixel_of(error.place)


def _brightest_source(comparison, place, compact, width):
    """The view of the brightest pixel of a channel: of a few beams about a ``compact``
    source, wider about a spot in an extended one."""
    distance = np.hypot(*(compact - np.asarray(place)).T)
    is_source = bool(np.any(distance <= 0.5 * width))
    beams = BEAMS_ABOUT_A_SOURCE if is_source else BEAMS_IN_ZOOM
    return _View(
        "_brightest_source",
        f"The brightest {'source' if is_source else 'spot'}",
        _region_around(comparison, place, 0.5 * beams * width),
        place,
        is_source=is_source,
    )


def _faintest_source(comparison, channel, peak):
    """How bright a source of the known sky is at least in Jy/beam: a number, or a plane
    for an image that is corrected for the primary beam."""
    noise = comparison.noise_of(channel, [comparison.stokes[comparison.first_plane]])
    if not np.isfinite(noise).any():
        return _LEVEL_OF_SOURCES * peak
    return BRIGHT_TIMES_NOISE * noise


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
        float(comparison._numbers_of(channel)["PEAK"]),
    )


def _compact_sources(comparison, first, channel):
    """The pixels ``(l, m)`` of the brightest compact sources of the known sky,
    ``[n_source, 2]``, from its :class:`_FirstPlane`."""
    from astroviper.processing_functions.image_analysis.known_sky_comparison import (
        brightest_compact_sources,
    )

    faintest = _faintest_source(comparison, channel, first.peak)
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

    faintest = float(np.nanmin(_faintest_source(comparison, channel, first.peak)))
    with_beam = first.with_beam
    extended = without_compact_sources(first.sky, with_beam, faintest, first.level)
    if extended is not None:
        (with_beam,) = convolve_with_restoring_beam(
            [extended],
            comparison.beam(channel),
            comparison.cell_size,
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
    return _View(
        "_extended_source",
        "The brightest extended source",
        _region(pixels),
        tuple((axis.start + axis.stop) // 2 for axis in pixels),
        peak=peak,
        brighter=_about_a_brighter_source(
            comparison, first.with_beam[tuple(pixels)], channel, peak
        ),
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


def _region_around(comparison, place, reach):
    """The pixels at most ``reach`` pixels away from a pixel along ``l`` and ``m``."""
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
    return f"Shown is {_lower(view.title)}, {shown} {unit}"


def _lower(text):
    """``text`` with a small first letter."""
    return text[:1].lower() + text[1:]


class _Plate(NamedTuple):
    """What stands on the image of the error of a plane, and ``l`` and ``m`` of its circle
    or ``None``."""

    text: str
    place: tuple | None = None


def _plates_of(errors):
    """The plates with the largest errors, ``{plane: _Plate}``."""
    from astroviper.distributed_applications.reports.figure_style import part_text

    plates = {}
    for plane, error in errors.items():
        if error.is_noise:
            plates[plane] = _Plate(_NO_ERROR)
            continue
        in_noise = np.isfinite(error.times_noise)
        text = [f"= {times_noise_text(error.times_noise)}"] if in_noise else []
        if np.isfinite(error.part):
            text.insert(0, f"largest error {part_text(error.part)}")
        else:
            text = [f"largest error {times_noise_text(error.times_noise)}"]
        plates[plane] = _Plate("\n".join(text), error.place)
    return plates


def _plates_at_the_source(comparison, planes, channel, place):
    """The plates with the errors at the pixel ``(l, m)`` of a source, ``{plane:
    _Plate}``."""
    from astroviper.distributed_applications.reports.figure_style import part_text
    from astroviper.processing_functions.image_analysis.known_sky_comparison import (
        LINEAR_POLARIZATION,
    )

    pixel = _region(place)
    (error,), _ = _at_exact_places(comparison, planes, channel, place, ["ERROR"])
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
    view : _View

    Returns
    -------
    part : xarray.Dataset
        The comparison of its region, with the errors as parts of the peak of the view if
        it has one.
    numbers : xarray.Dataset
        Of this part, from
        :func:`~astroviper.processing_functions.image_analysis.known_sky_comparison.known_sky_error_statistics`.
    plates : dict
        What stands on the images of the errors, ``{plane: _Plate}``.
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
    numbers = known_sky_error_statistics(part, noise_there)
    if view.is_source:
        plates = _plates_at_the_source(comparison, planes, channel, view.place)
    else:
        has_peak = view.peak is not None or comparison.is_bright(channel)
        plates = _plates_of(_errors_of(numbers, channel, has_peak))
    return part, numbers, plates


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
    view : _View
    views : list of _View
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
    part, numbers, plates = part_of_view(comparison, planes, channel, view)
    texts, places = [], {}
    if is_whole:
        texts, places = _other_views(comparison, channel, views, compact)
    elif _region_text(comparison, view):
        texts = [f"{_region_text(comparison, view)}."]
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
    view, *others = views
    texts = []
    shown = _region_text(comparison, view)
    if shown:
        texts.append(f"{shown}.")
        errors = comparison.errors[channel]
        if all(errors[label].is_noise for label in comparison.stokes):
            texts.append(f"There is {_NO_ERROR} outside of it, either.")
        else:
            outside = [
                label
                for label in comparison.stokes
                if not errors[label].is_noise
                and not _holds(view.region, comparison._pixel_of(errors[label].place))
            ]
            for label in outside:
                texts.append(
                    f"The largest error of {plane_name(label)} lies outside of it: "
                    f"{_error_text(comparison, errors[label])}."
                )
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
                f"{_lower(other.title)} ({letter})"
                for letter, other in zip(_LETTERS, inside, strict=False)
            ]
        )
        one = len(marks) == 1
        texts.append(
            f"Circle{'' if one else 's'} with {'a letter' if one else 'letters'}: {named}, "
            f"with {'a figure of its own' if one else 'figures of their own'}."
        )
    return texts, {"marks": marks, "circles": circles}


def _compared_plane(part, name, labels, factor=1.0):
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
    view : _View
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
    from astroviper.processing_functions.image_analysis.known_sky_comparison import (
        LINEAR_POLARIZATION,
    )

    peak = float(part["PEAK"])

    def images_of(labels):
        return {
            "known_sky": _compared_plane(part, "KNOWN_SKY", labels),
            "restored": _compared_plane(part, "RESTORED", labels),
            "error": _compared_plane(part, "ERROR", labels, 1.0 if has_peak else peak),
        }

    def noise_of(labels):
        noise = comparison.noise_of(channel, labels)
        return noise.isel(view.region).values if np.ndim(noise) else noise

    def noise_and_scale(noise):
        # The noise of a source without polarization does not look like a signal.
        noise = _smallest(noise)
        return {"noise": noise, "at_least": max(0.01 * peak, 10.0 * (noise or 0.0))}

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
            **noise_and_scale(noise_of([label])),
        }
        for label in stokes
    ]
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
                **noise_and_scale(noise),
                "electric_field": [
                    (
                        *(_compared_plane(part, name, [label]) for label in ("Q", "U")),
                        None if comparison.noise is None else noise,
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
    if any(row["circle"] is not None for row in rows):
        has_others = any(len(values) for values in places.values())
        explanation.append(
            f"Circle{' at the errors' if has_others else ''}: "
            + (
                "the source."
                if view.is_source
                else "the largest error, that with the largest multiple of the noise at "
                "its place."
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
        " ".join([*explanation, *texts]),
        comparison.beam(channel),
        comparison.why_not_compared(channel, part, view.brighter),
        error_unit=None if has_peak else "Jy/beam",
        **places,
    )


def _text_on_the_peak(comparison, view):
    """What the peak is that the errors of a view are divided by."""
    if view.peak is not None:
        return "the largest value of the true sky with the beam in this source"
    return (
        f"the largest value of the true sky with the beam in {_peak_name(comparison)}"
    )


def _smallest(noise):
    """The smallest value of a number or a plane; ``None`` if it is not known."""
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
            "There is no figure of the error at each angular scale: the true sky is at no "
            "scale above the noise."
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
        explanation += (
            f" Left out: {planes_text(left_out)}, whose true sky is at no scale above the "
            "noise."
        )
    document.figure(
        plot_error_of_angular_scales(
            curves,
            "Error of the restored image at each angular scale"
            + (f": {_lower(view.title)}" if view.name else ""),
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
    left_out : list of str
        The planes that are at no scale above the noise.
    plane_of_noise : str
        The plane of the noise, ``""`` without one.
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
    if "MODEL_ERROR" in part and comparison.noise is not None:
        sizes = [rms(residual_of(label)) for label in comparison.stokes]
        if min(sizes) > 0:
            plane_of_noise = comparison.stokes[int(np.argmin(sizes))]
            _, noise = at_scales(residual_of(plane_of_noise))
    curves, left_out = [], []
    for label in comparison.stokes:
        scale, known_sky = at_scales(plane_of("KNOWN_SKY", label))
        least = np.maximum(noise, 1e-6 * peak)
        if not np.any(known_sky > least):
            left_out.append(label)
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


def _at_exact_places(comparison, planes, channel, pixels, names):
    """The images of a comparison at the exact places of compact sources.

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
        values_at_places(planes[name].values, places, comparison.l, comparison.m)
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
    values, places = _at_exact_places(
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
                "The flux of a compact source is the brightness of the image at its "
                "place, with everything around it that the beam holds."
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
    part_factor, part = part_unit(np.max(np.abs(difference / true)))
    table = pd.DataFrame(
        {
            f"to the east ({frame.unit})": places[listed, 0] * frame.factor,
            f"to the north ({frame.unit})": places[listed, 1] * frame.factor,
            **columns_in_one_unit(
                {comparison.flux_name: true, "measured flux": measured}, "Jy"
            ),
            f"difference / true flux ({part})": part_factor * (difference / true),
            "difference / noise": difference / noise,
        },
        index=pd.Index(numbers[listed], name="source"),
    )
    document.table(
        table,
        caption="The brightest compact sources of the true sky, with the numbers of the "
        "sources of the image: offsets from the centre of the image, and the brightness of "
        f"the true sky with the beam and of the restored image there. {subtitle}",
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
    view : _View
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
        "noise / peak": noise / peak,
    }
    if "LARGEST_MODEL_ERROR" in numbers:
        parts["model alone, largest error"] = values_of("LARGEST_MODEL_ERROR")
        parts["model alone, rms error"] = values_of("RMS_MODEL_ERROR")
    where = "this region" if view.name else "the image"
    caption = f"Of all compared pixels of {where}. "
    if has_peak:
        factor, unit = part_unit(float(numbers["LARGEST_ERROR"].max()))
        columns |= {
            f"{name} ({unit})": factor * values for name, values in parts.items()
        }
        caption += (
            "The errors are parts of the peak, "
            f"{_text_on_the_peak(comparison, view)}. The largest error is that with the "
            "largest multiple of the noise at its place. The noise is the rms of F that it "
            "alone gives."
        )
        if "LARGEST_MODEL_ERROR" in numbers:
            caption += (
                " The error of the model alone is (model \N{MINUS SIGN} true sky) with "
                "the beam / peak: the residual with its noise is left out."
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
        part_text,
        part_unit,
    )
    from astroviper.processing_functions.image_analysis.known_sky_comparison import (
        LINEAR_POLARIZATION,
        polarization_angle_error,
    )

    names = list(comparison.stokes)
    known, restored = (
        np.array([comparison.flux_of(part, name, label, channel) for label in names])
        for name in ("KNOWN_SKY", "RESTORED")
    )
    noise = np.array(
        [
            comparison._noise_of_flux(channel, [label], view.region, part["COMPARED"])
            for label in names
        ]
    )
    difference = restored - known
    in_noise = np.full(len(names), np.nan)
    np.divide(difference, noise, out=in_noise, where=noise > 0)
    # A plane without flux has no relative error.
    has_flux = np.abs(known) > 1e-3 * np.nanmax(np.abs(known), initial=0.0)
    has_flux &= ~(np.abs(known) < CLEAR_TIMES_NOISE * noise)
    of_true = np.full(len(names), np.nan)
    np.divide(difference, known, out=of_true, where=has_flux)

    angle = np.nan
    if {"Q", "U"} <= set(names) and comparison.noise is not None:
        level = comparison.noise_of(channel, ["Q", "U"])
        level = level.isel(view.region) if np.ndim(level) else level
        angle, _ = polarization_angle_error(part, level, BRIGHT_TIMES_NOISE)
        angle = np.degrees(float(angle))
    part_factor, part_name = part_unit(np.nanmax(np.abs(of_true), initial=0.0))
    fluxes = {
        comparison.flux_name: _or_zero(known, noise),
        "flux in the restored image": restored,
        "noise of the flux": noise,
    }
    columns = {
        **columns_in_one_unit(fluxes, "Jy"),
        "difference / noise": in_noise,
        f"difference / true flux ({part_name})": part_factor * of_true,
    }
    caption = "Fluxes of the region that the figures show."
    if np.isfinite(noise).any():
        caption += (
            " The noise of a flux is that of the residual times the root of the number of "
            "its beams in the region."
        )
        if not has_flux.all():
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
    first = comparison.first_plane
    if in_noise[first] < -CLEAR_TIMES_NOISE and of_true[first] < 0:
        document.text(
            f"{part_text(-of_true[first])} of the flux of "
            f"{plane_name(names[first])} is missing, {times_noise_text(-in_noise[first])}. "
            "The usual causes: the deconvolution left it in the residual, or it lies in "
            "structures that are larger than the scale of the shortest baseline."
        )


def _add_table_of_the_source(document, comparison, planes, channel, view):
    """The flux of the compact source of a view in each plane, and its position."""
    from astroviper.distributed_applications.reports.figure_style import (
        columns_in_one_unit,
        part_unit,
    )

    pixel = _region(view.place)
    values, _ = _at_exact_places(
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
        f"The flux of {_lower(view.title)}: the brightness at its place. "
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
    peak = statistics["PEAK"].values[:, np.newaxis]
    bright = comparison.bright
    noise = statistics["NOISE"].values
    of_weights = noise / comparison.times_noise_of_weights[channels]
    times_noise = statistics["LARGEST_ERROR_TIMES_NOISE"].values
    has_noise = np.isfinite(times_noise).any()
    faint = np.where(bright[:, None], 1.0, np.nan)
    parts = [
        faint * values
        for values in (
            statistics["LARGEST_ERROR"].values,
            statistics["RMS_ERROR"].values,
            noise / peak,
            of_weights / peak,
        )
    ]
    if len(channels) <= MAX_CHANNELS_IN_TABLES:
        factor, unit = part_unit(np.nanmax(parts[0], initial=0.0))
        names = ("largest error", "rms of F", "noise / peak")
        columns = {
            f"{name} ({unit})": factor * values.ravel()
            for name, values in zip(names, parts, strict=False)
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
    drawn[:, rows] = parts
    if has_noise:
        drawn[0, rows] = times_noise
    shade = np.zeros(len(shown), dtype=bool)
    shade[rows[~bright]] = True
    explanation = []
    if comparison.is_sample:
        explanation.append(
            f"The {len(channels)} of {comparison.n_channels} channels that are compared."
        )
    if has_noise:
        explanation.append(
            "Above: the largest multiple of the noise at its place that the difference "
            "(restored image \N{MINUS SIGN} true sky with the beam) reaches; dashed: "
            f"{times_noise_text(CLEAR_TIMES_NOISE)}, below it a value may be a peak of the "
            "noise. Below: the rms of F, the difference divided by the peak"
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
    document.figure(
        plot_known_sky_errors(
            comparison.frequency[shown],
            comparison.stokes,
            *drawn[:3],
            "Error of each channel against the true sky",
            f"{comparison.restored_name}.",
            " ".join(explanation),
            noise_of_weights=drawn[3],
            clear_from=CLEAR_TIMES_NOISE if has_noise else None,
            shade=shade if shade.any() else None,
        ),
        "true_sky_comparison_channels",
    )
    if not bright.any():
        return
    (errors,) = known_sky_errors(comparison)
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
