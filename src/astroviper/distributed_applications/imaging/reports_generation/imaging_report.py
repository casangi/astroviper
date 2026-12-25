"""Sections of the reports that the imaging applications share.

A section takes the images as one dataset with the dimensions ``(time, frequency,
polarization, l, m)`` and the names of the variables of a cube's image store
(``SKY_RESTORED``, ``PRIMARY_BEAM``, ``BEAM_FIT_PARAMS_SKY_RESTORED``, ...). It may be
opened lazily: a section holds the planes of one channel in memory at a time. The sections
do not know the application, which opens its images and puts the sections together.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

# The restored images in the order in which they are taken, and what they are.
_RESTORED_IMAGES = {
    "SKY_RESTORED_PRIMARY_BEAM_CORRECTED": "corrected for the primary beam",
    "SKY_RESTORED": "not corrected for the primary beam",
}
_BEAMS = (
    "BEAM_FIT_PARAMS_SKY_RESTORED",
    "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION",
)
# The angle of the linear polarization is compared where the known sky with the beam is
# brighter than so many times the noise, and the channel with the largest error is sought
# among those with such a peak: F of a fainter channel tells only the noise.
BRIGHT_TIMES_NOISE = 10.0
# An image that is wider than so many beams gets pictures of its parts.
MAX_BEAMS_IN_IMAGE = 80
BEAMS_IN_ZOOM = 24
# The faintest extended source that is looked for, as a part of the brightest pixel.
FAINTEST_EXTENDED_SOURCE = 1e-3
# At most this many compact sources of the known sky are compared; the brightest of them
# are listed.
MAX_COMPARED_SOURCES = 50
MAX_LISTED_SOURCES = 10
# A compact source is less than a dot of the picture of a wide image: circles about the
# brightest ones show where they are.
MAX_CIRCLED_SOURCES = 20
# From this many channels on, what belongs to a channel is a figure, not a table.
MIN_CHANNELS_IN_FIGURES = 3


def channel_text(channel, frequency):
    """``"Channel 3 (of 0 to 11), 3.05 GHz"``, or ``"3.05 GHz"`` for the only one.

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
    return f"Channel {channel} (of 0 to {len(frequency) - 1}), {place}"


def ranges_text(numbers):
    """``"0 to 40, 77, 160 to 199"`` for sorted whole numbers."""
    numbers = np.asarray(numbers)
    runs = np.split(numbers, np.flatnonzero(np.diff(numbers) > 1) + 1)
    return ", ".join(
        str(run[0]) if len(run) == 1 else f"{run[0]} to {run[-1]}" for run in runs
    )


def _rms(values):
    """The rms of the finite values, NaN without any."""
    values = np.atleast_1d(np.asarray(values, dtype=np.float64))
    values = values[np.isfinite(values)]
    return float(np.sqrt(np.mean(values**2))) if values.size else np.nan


class KnownSkyComparison:
    """The channels of an image against the known sky.

    The numbers of all channels are made at the start, with the planes of one channel in
    memory at a time.

    Parameters
    ----------
    img_xds : xarray.Dataset
        The images; see the text of the module.
    known_sky_image : str
        Image of the known sky in Jy/pixel, as
        :func:`~astroviper.distributed_applications.simulation.simulate_processing_set.simulate_processing_set`
        takes it (``sky_model_image``) or writes it (``sky_image_params``).
    primary_beam_limit : float
        The image is compared where the primary beam is not below this level.
    noise : xarray.DataArray, optional
        Noise of the residual in Jy/beam with the dimensions ``(time, frequency,
        polarization)``.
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
    statistics : xarray.Dataset or None
        The numbers of
        :func:`~astroviper.processing_functions.image_analysis.known_sky_comparison.known_sky_error_statistics`
        with the dimensions ``(frequency, polarization)`` and the coordinate ``channel``;
        ``None`` if nothing was compared.
    brightest, worst : int
        The channel with the most flux in the known sky, and that with the largest error
        among the channels that are brighter than :data:`BRIGHT_TIMES_NOISE` times the
        noise.
    """

    def __init__(
        self,
        img_xds,
        known_sky_image,
        *,
        primary_beam_limit,
        noise=None,
        turned_to_north=False,
        fft_backend,
        processing_function_threads,
    ):
        import xarray as xr

        self.known_sky_image = known_sky_image
        self.primary_beam_limit = primary_beam_limit
        self.noise = noise
        self.turned_to_north = turned_to_north
        self.fft = {
            "fft_backend": fft_backend,
            "processing_function_threads": processing_function_threads,
        }
        self.notes, self.statistics = [], None
        self.stokes = [str(label) for label in img_xds["polarization"].values]
        self.frequency = np.asarray(img_xds["frequency"].values, dtype=np.float64)
        self.l, self.m = img_xds["l"].values, img_xds["m"].values
        self.cell_size = abs(float(self.l[1] - self.l[0]))
        self.restored = next(
            (name for name in _RESTORED_IMAGES if name in img_xds), "SKY_RESTORED"
        )
        self.corrected = self.restored.endswith("CORRECTED")
        if not self._open_known_sky(img_xds) or not self._choose_images(img_xds):
            return
        numbers, left_out = {}, {}
        for channel in range(len(self.frequency)):
            try:
                comparison = self.compare(channel)
            except ValueError as error:
                left_out.setdefault(str(error), []).append(channel)
                continue
            numbers[channel] = self._numbers(channel, comparison)
        for reason, channels in left_out.items():
            self.notes.append(
                f"Not compared: channel {ranges_text(channels)}. {reason}"
            )
        if not numbers:
            return
        self.statistics = xr.concat(numbers.values(), "frequency").assign_coords(
            channel=("frequency", list(numbers))
        )
        self._choose_channels()
        self._note_flux_that_is_not_compared()

    def _open_known_sky(self, img_xds):
        """Open the known sky, and check that it belongs to the image."""
        from xradio.image import open_image

        from astroviper.processing_functions.image_analysis.known_sky_comparison import (
            check_known_sky_grid,
        )

        known_sky_xds = open_image(self.known_sky_image, do_sky_coords=False)
        self.known_sky = known_sky_xds["SKY"].isel(time=0)
        labels = [str(label) for label in known_sky_xds["polarization"].values]
        if not set(labels) & set(self.stokes):
            self.notes.append(
                f"No comparison with the true sky: {self.known_sky_image} has the planes "
                f"{', '.join(labels)}, the image {', '.join(self.stokes)}."
            )
            return False
        missing = [label for label in self.stokes if label not in labels]
        if missing:
            self.notes.append(
                f"The true sky has no Stokes {', '.join(missing)}: it counts as 0 there, "
                "as in a simulation."
            )
        try:
            frames = check_known_sky_grid(known_sky_xds, img_xds)
        except ValueError as error:
            self.notes.append(self._other_grid(img_xds, error))
            return False
        if frames:
            self.notes.append(
                f"The centre of the true sky has the same numbers as that of the image, but "
                f"{frames}. They are taken for the same place; "
                "image_params['direction_reference'] names the frame of an image."
            )
        known_frequency = np.asarray(self.known_sky["frequency"].values, np.float64)
        self.known_plane = np.abs(known_frequency - self.frequency[:, None]).argmin(1)
        if known_frequency.size > 1:
            distance = np.abs(known_frequency[self.known_plane] - self.frequency)
            if distance.max() > 1e-9 * self.frequency.max():
                self.notes.append(
                    f"The true sky has {known_frequency.size} planes: each channel is "
                    "compared with the one that is nearest in frequency, at most "
                    f"{distance.max() / 1e6:.4g} MHz away."
                )
        return True

    def _other_grid(self, img_xds, error):
        """The note on a known sky whose pixels are not those of the image."""
        from astroviper.distributed_applications.reports.figure_style import (
            angle_unit,
            number_text,
        )
        from astroviper.processing_functions.visibility_prediction.image_point_sources import (
            image_reference_direction,
        )

        cells = [float(axis[1] - axis[0]) for axis in (self.l, self.m)]
        size = [len(self.l), len(self.m)]
        unit, factor = angle_unit(self.cell_size, beam=True)
        direction = image_reference_direction(img_xds)
        params = {"image_store": "sky.img.zarr", "image_size": size, "cell_size": cells}
        frame = ""
        if direction is not None:
            params["phase_direction"] = direction[0].tolist()
            frame = f" (a direction in {direction[1]})"
        return (
            f"No comparison with the true sky: {self.known_sky_image} has other pixels "
            f"than the image: {error}. The image has {size[0]} \N{MULTIPLICATION SIGN} "
            f"{size[1]} pixels of {number_text(self.cell_size * factor)} {unit}. The true "
            "sky needs the same cells at the same places, and may have more or fewer of "
            "them. simulate_processing_set writes it with sky_image_params = "
            f"{params}{frame}."
        )

    def _choose_images(self, img_xds):
        """Choose the variables to compare."""
        names = [self.restored, "SKY_MODEL", "PRIMARY_BEAM"]
        if self.restored not in img_xds:
            names.append("SKY_RESIDUAL")
        self.beams = next((name for name in _BEAMS if name in img_xds), None)
        names = [name for name in names if name in img_xds]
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
        self.images = img_xds[[*names, self.beams]].isel(time=0)
        return True

    @property
    def restored_name(self):
        """What the restored image is, in words."""
        if self.restored in self.images:
            return f"The restored image is {_RESTORED_IMAGES[self.restored]}"
        return "The restored image is the model with the beam plus the residual"

    def known_sky_plane(self, channel, stokes=None):
        """The known sky (Jy/pixel) on the pixels of the image, in one channel."""
        from astroviper.processing_functions.image_analysis.known_sky_comparison import (
            known_sky_on_image,
        )

        images = self.images if stokes is None else self.images.sel(polarization=stokes)
        plane = self.known_sky.isel(frequency=self.known_plane[channel])
        return known_sky_on_image(plane, images)

    def compare(self, channel):
        """The comparison of one channel, from
        :func:`~astroviper.processing_functions.image_analysis.known_sky_comparison.compare_with_known_sky`."""
        from astroviper.processing_functions.image_analysis.known_sky_comparison import (
            compare_with_known_sky,
        )

        return compare_with_known_sky(
            self.images.isel(frequency=channel).load(),
            self.known_sky_plane(channel),
            restored=self.restored,
            beam_fit_params=self.beams,
            primary_beam_corrected=self.corrected,
            primary_beam_limit=self.primary_beam_limit,
            turned_to_north=self.turned_to_north,
            **self.fft,
        )

    def beam(self, channel):
        """The restoring beam of a channel, ``[major, minor, position angle]`` in rad."""
        beams = self.images[self.beams].isel(frequency=channel, polarization=0)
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

    def noise_of_flux(self, channel, stokes, region, compared):
        """The noise in Jy of the flux in the ``compared`` pixels of a ``region``, for a
        noise that is independent from beam to beam."""
        noise = self.noise_of(channel, stokes)
        if np.ndim(noise):
            variance = float((noise.isel(region) ** 2).where(compared).sum())
        else:
            variance = noise**2 * int(compared.sum())
        return np.sqrt(variance * self.beams_in_a_pixel(channel))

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
        if self.noise is None:
            return np.nan
        noise = _rms(
            self.noise.isel(time=0, frequency=channel).sel(polarization=stokes)
        )
        if self.corrected and "PRIMARY_BEAM" in self.images:
            return noise / self._primary_beam(channel)
        return noise

    def _primary_beam(self, channel):
        """The primary beam of a channel where it is not below the limit, else NaN."""
        level = self.images["PRIMARY_BEAM"].isel(frequency=channel, polarization=0)
        level = level.drop_vars("polarization").load()
        return level.where(level >= self.primary_beam_limit)

    def level_of_known_sky(self, channel):
        """The primary beam that multiplies the known sky in the comparison of a channel,
        or ``None``."""
        if self.corrected or "PRIMARY_BEAM" not in self.images:
            return None
        return (
            self.images["PRIMARY_BEAM"].isel(frequency=channel, polarization=0).values
        )

    def _numbers(self, channel, comparison):
        """The numbers of a channel for the table and the figure of all channels."""
        import xarray as xr

        from astroviper.processing_functions.image_analysis.known_sky_comparison import (
            known_sky_error_statistics,
        )

        numbers = known_sky_error_statistics(comparison)
        first = comparison["KNOWN_SKY"].isel(polarization=self._first_plane)
        numbers["FLUX"] = (
            first.where(comparison["COMPARED"])
            .sum(dtype=np.float64)
            .drop_vars("polarization")
        )
        numbers["PEAK"] = comparison["PEAK"]
        noise = [_rms(self.noise_of(channel, [label])) for label in self.stokes]
        numbers["NOISE"] = xr.DataArray(
            noise, dims="polarization", coords={"polarization": self.stokes}
        ).reindex(polarization=numbers["polarization"])
        return numbers

    @property
    def _first_plane(self):
        return self.stokes.index("I") if "I" in self.stokes else 0

    def _choose_channels(self):
        """Choose the channels of the figures."""
        channels = self.statistics["channel"].values
        flux = self.statistics["FLUX"].values
        # Of channels with nearly the same flux that in the middle.
        most = channels[flux >= flux.max() - 1e-3 * abs(flux.max())]
        self.brightest = int(most[len(most) // 2])
        noise = self.statistics["NOISE"].isel(polarization=self._first_plane)
        faint = (self.statistics["PEAK"].values < BRIGHT_TIMES_NOISE * noise.values) & (
            channels != self.brightest
        )
        self.bright = ~faint
        errors = self.statistics["LARGEST_ERROR"].max("polarization").values
        self.worst = int(channels[np.argmax(np.where(faint, 0.0, errors))])
        if faint.any():
            self.notes.append(
                f"The true sky of channel {ranges_text(channels[faint])} is fainter than "
                f"{BRIGHT_TIMES_NOISE:g} times the noise: F tells only the noise there, "
                "and the largest error is sought in the other channels."
            )

    def _note_flux_that_is_not_compared(self):
        """Tell which part of the flux lies outside of the compared pixels."""
        plane = self.known_sky.isel(frequency=self.known_plane[self.brightest])
        labels = [str(label) for label in plane["polarization"].values]
        stokes = self.stokes[self._first_plane]
        if stokes not in labels:
            return
        total = float(plane.isel(polarization=labels.index(stokes)).sum())
        on_image = self.known_sky_plane(self.brightest, [stokes]).isel(polarization=0)
        inside = float(on_image.sum())
        reached = inside
        if "PRIMARY_BEAM" in self.images:
            level = self._primary_beam(self.brightest)
            reached = float(on_image.drop_vars("polarization").where(level > 0).sum())
        if not total:
            return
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
                    f"{100.0 * part:.2g} % of the flux of the true sky lies {place} and "
                    "is not compared."
                )


class _View(NamedTuple):
    """A part of a channel that has figures of its own.

    ``name`` ends the names of its figures, ``title`` says what it shows, ``region`` holds
    its pixels along ``l`` and ``m`` as slices, and ``place`` is the pixel ``(l, m)`` of
    what it is about. The errors are parts of the peak in it if ``own_peak`` is set, and
    ``all_stokes`` asks for the second figure with all Stokes planes."""

    name: str
    title: str
    region: dict
    place: tuple = (0, 0)
    own_peak: bool = False
    all_stokes: bool = False


def add_known_sky_comparison(document, comparison, shortest_baseline=None):
    """The section that compares the restored image with the known sky.

    An image that is much wider than its beam also gets pictures of its brightest source,
    of its brightest extended source and of the place of the largest error.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    comparison : KnownSkyComparison
    shortest_baseline : float, optional
        In metres, for a mark in the figure of the angular scales.
    """
    document.section("Comparison with the true sky")
    if comparison.statistics is None:
        for note in comparison.notes:
            document.note(note)
        return
    document.text(_known_sky_summary(comparison))
    channels = list(dict.fromkeys([comparison.brightest, comparison.worst]))
    for channel in channels:
        planes = comparison.compare(channel)
        sources = _compact_sources(comparison, planes, channel)
        views = _views(comparison, planes, channel)
        for view in views:
            if len(views) > 1 or len(channels) > 1:
                where = channel_text(channel, comparison.frequency)
                document.subsection(
                    view.title
                    if len(channels) == 1
                    else f"{where}: {_lower(view.title)}"
                )
            _add_view(document, comparison, planes, channel, view, views, sources)
        if channel == comparison.brightest:
            # In a large image the noise would hide the errors of the source.
            source = next((view for view in views if "extended" in view.name), views[0])
            _add_error_of_scales(
                document, comparison, planes, channel, source, shortest_baseline
            )
            _add_source_fluxes(document, comparison, planes, channel, sources)
    _add_known_sky_channels(document, comparison)
    for note in comparison.notes:
        document.note(note)


def _known_sky_summary(comparison):
    """What was compared, and the largest errors, in words."""
    from astroviper.distributed_applications.reports.figure_style import part_text

    statistics = comparison.statistics.sel(polarization=comparison.stokes)
    statistics = statistics.isel(frequency=np.flatnonzero(comparison.bright))
    largest = statistics["LARGEST_ERROR"].max("frequency").values
    rms = np.sqrt((statistics["RMS_ERROR"] ** 2).mean("frequency")).values
    errors = "; ".join(
        f"{_plane_name(label)} {part_text(a)} (rms {part_text(b)})"
        for label, a, b in zip(comparison.stokes, largest, rms, strict=True)
    )
    brought = (
        "The true sky is convolved with the restoring beam."
        if comparison.corrected or "PRIMARY_BEAM" not in comparison.images
        else "The true sky is multiplied by the primary beam and convolved with the "
        "restoring beam."
    )
    return (
        f"The restored image against the true sky {comparison.known_sky_image}. "
        f"{comparison.restored_name}. {brought} The error is F = (restored image "
        "\N{MINUS SIGN} true sky with the beam) / peak, with the largest value of the "
        f"true sky with the beam in {_peak_name(comparison)} as the peak. Largest |F|: "
        f"{errors}."
    )


def _plane_name(label):
    """``"Stokes Q"``, or the label if it is not that of a Stokes plane."""
    return f"Stokes {label}" if label in ("I", "Q", "U", "V") else str(label)


def _peak_name(comparison):
    return "Stokes I" if "I" in comparison.stokes else "all planes"


def _views(comparison, planes, channel):
    """The parts of a channel that get figures, a list of :class:`_View`.

    The first one is the region with the emission. An image that is wider than
    :data:`MAX_BEAMS_IN_IMAGE` beams also gets, in the channel with the most flux, its
    brightest source and its brightest extended source, and in that with the largest error
    the place of this error.
    """
    from astroviper.processing_functions.image_analysis.known_sky_comparison import (
        region_of_emission,
    )

    known_sky = planes["KNOWN_SKY"].where(planes["COMPARED"])
    width = comparison.beam_width(channel) / comparison.cell_size
    most_pixels = MAX_BEAMS_IN_IMAGE * width
    shape = (len(comparison.l), len(comparison.m))
    whole = _region((slice(0, shape[0]), slice(0, shape[1])))
    region = _region(region_of_emission(known_sky.values, width))
    extended = None
    if max(shape) > most_pixels:
        extended = _extended_source(comparison, planes, channel)
    if extended is not None:
        # It may be fainter than what the region holds.
        region = {
            axis: slice(
                min(region[axis].start, extended[axis].start),
                max(region[axis].stop, extended[axis].stop),
            )
            for axis in region
        }
        if _n_pixels(region) > 0.5 * _n_pixels(whole):
            region = whole
    title = "The whole image" if region == whole else "The region with the emission"
    views = [_View("", title, region, all_stokes=True)]
    if _length(region) <= most_pixels:
        return views

    if channel == comparison.brightest:
        brightness = np.abs(known_sky).max("polarization").fillna(0.0).values
        source = np.unravel_index(np.argmax(brightness), shape)
        is_extended = extended is not None and _holds(extended, source)
        has_view = extended is not None and _n_pixels(extended) <= 0.5 * _n_pixels(
            region
        )
        if not (has_view and is_extended and _length(extended) <= most_pixels):
            views.append(
                _View(
                    "_brightest_source",
                    f"The brightest {'spot' if is_extended else 'source'}",
                    _region_around(comparison, channel, source),
                    source,
                    own_peak=True,
                )
            )
        if has_view:
            views.append(
                _View(
                    "_extended_source",
                    "The brightest extended source",
                    extended,
                    tuple((axis.start + axis.stop) // 2 for axis in extended.values()),
                    own_peak=True,
                    all_stokes=True,
                )
            )
    if channel == comparison.worst:
        errors = np.abs(planes["ERROR"]).max("polarization").fillna(0.0).values
        place = np.unravel_index(np.argmax(errors), shape)
        noise = comparison.noise_of(channel, comparison.stokes)
        noise = noise.values[place] if np.ndim(noise) else noise
        # A peak of the noise is no error of the imaging.
        is_noise = errors[place] * float(planes["PEAK"]) < BRIGHT_TIMES_NOISE * noise
        if not is_noise and not any(_holds(view.region, place) for view in views[1:]):
            views.append(
                _View(
                    "_largest_error",
                    "The region of the largest error",
                    _region_around(comparison, channel, place),
                    place,
                )
            )
    return views


def _extended_source(comparison, planes, channel):
    """The pixels of the brightest extended source, or ``None``."""
    from astroviper.processing_functions.image_analysis.known_sky_comparison import (
        brightest_extended_source,
    )

    stokes = comparison.stokes[comparison._first_plane]
    faintest = FAINTEST_EXTENDED_SOURCE * float(planes["PEAK"])
    noise = _smallest(comparison.noise_of(channel, [stokes]))
    if noise is not None:
        faintest = max(faintest, BRIGHT_TIMES_NOISE * noise)
    pixels = brightest_extended_source(
        comparison.known_sky_plane(channel, [stokes]).values[0],
        planes["KNOWN_SKY"].sel(polarization=stokes).values,
        planes["COMPARED"].values,
        comparison.beam_width(channel) / comparison.cell_size,
        faintest,
        comparison.level_of_known_sky(channel),
    )
    return None if pixels is None else _region(pixels)


def _compact_sources(comparison, planes, channel):
    """The pixels ``(l, m)`` of the brightest compact sources of the known sky,
    ``[n_source, 2]``."""
    from astroviper.processing_functions.image_analysis.known_sky_comparison import (
        brightest_compact_sources,
    )

    stokes = comparison.stokes[comparison._first_plane]
    return brightest_compact_sources(
        comparison.known_sky_plane(channel, [stokes]).values[0],
        planes["KNOWN_SKY"].sel(polarization=stokes).values,
        planes["COMPARED"].values,
        float(comparison.beam(channel)[0]) / comparison.cell_size,
        comparison.level_of_known_sky(channel),
        MAX_COMPARED_SOURCES,
    )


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


def _region_around(comparison, channel, place):
    """The pixels at most half of :data:`BEAMS_IN_ZOOM` beams away from a pixel."""
    width = comparison.beam_width(channel) / comparison.cell_size
    reach = int(np.ceil(0.5 * BEAMS_IN_ZOOM * width))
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


def _add_view(document, comparison, planes, channel, view, views, sources):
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
    sources : numpy.ndarray, [n_source, 2]
        The pixels of the brightest compact sources, for circles in a wide image.
    """
    from astroviper.distributed_applications.reports.figure_style import part_text
    from astroviper.processing_functions.image_analysis.known_sky_comparison import (
        comparison_of_region,
    )

    stokes = comparison.stokes
    subtitle = channel_text(channel, comparison.frequency)
    if comparison.brightest != comparison.worst:
        subtitle += (
            ", the channel with the most flux"
            if channel == comparison.brightest
            else ", the channel with the largest error"
        )
    subtitle += f". {comparison.restored_name}"
    if not comparison.corrected and "PRIMARY_BEAM" in comparison.images:
        subtitle += "; the true sky is multiplied by it"

    part = (
        comparison_of_region(planes, view.region)
        if view.own_peak
        else planes.isel(view.region)
    )
    texts, marks, circled, circles = [], [], [], []
    place = _region_text(comparison, view)
    if view is views[0]:
        if place:
            outside = np.abs(planes["ERROR"].values)
            outside[:, view.region["l"], view.region["m"]] = np.nan
            place += f"; outside of it |F| is at most {part_text(np.nanmax(outside))}"
        marks = [
            (comparison.l[other.place[0]], comparison.m[other.place[1]], str(number))
            for number, other in enumerate(views[1:], start=1)
        ]
        width = comparison.beam_width(channel) / comparison.cell_size
        if _length(view.region) > MAX_BEAMS_IN_IMAGE * width:
            circled = [place for place in sources if _holds(view.region, place)]
            circled = circled[:MAX_CIRCLED_SOURCES]
            # A circle with a number is enough.
            circles = [
                (comparison.l[place[0]], comparison.m[place[1]])
                for place in circled
                if all(
                    np.hypot(*np.subtract(place, other.place)) > width
                    for other in views[1:]
                )
            ]
    if place:
        texts.append(f"{place}.")
    if len(circled) > 1:
        texts.append(
            f"Circles: the {len(circled)} brightest compact sources of the true sky."
        )
    if marks:
        named = ", ".join(
            f"{_lower(other.title)} ({number})"
            for number, other in enumerate(views[1:], start=1)
        )
        texts.append(f"Circles with numbers: {named}, with figures of their own.")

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
            marks=marks,
            circles=circles,
        )
        document.figure(figure, f"{prefix}{view.name}{name}")

    add(first, has_field, "")
    if has_field and len(stokes) > 1 and view.all_stokes:
        add(stokes, False, "_stokes")
    whole = planes if view is views[0] else part
    _add_known_sky_tables(document, comparison, whole, part, channel, view)


def _draw_known_sky(
    comparison, part, channel, view, subtitle, stokes, has_field, texts, **places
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

    compared = part["COMPARED"]
    known_sky, restored = (
        part[name].where(compared) for name in ("KNOWN_SKY", "RESTORED")
    )
    error = part["ERROR"]

    def noise_of(labels):
        noise = comparison.noise_of(channel, labels)
        return noise.isel(view.region).values if np.ndim(noise) else noise

    peak = float(part["PEAK"])

    def noise_and_scale(noise):
        # The noise of a source without polarization does not look like a signal.
        noise = _smallest(noise)
        return {"noise": noise, "at_least": max(0.01 * peak, 10.0 * (noise or 0.0))}

    names = {"I": "Total intensity"} if has_field else {}
    rows = [
        {
            "name": names.get(label, _plane_name(label)),
            "known_sky": known_sky.sel(polarization=label).values,
            "restored": restored.sel(polarization=label).values,
            "error": error.sel(polarization=label).values,
            "signed": label != "I",
            "stretch": "asinh",
            **noise_and_scale(noise_of([label])),
        }
        for label in stokes
    ]
    factor, unit = brightness_unit(peak)
    explanation = [
        "F = (restored image \N{MINUS SIGN} true sky with the beam) / peak; the peak is "
        f"the largest value of the true sky with the beam in {_peak_name(comparison)}"
        + (" in this region, " if view.own_peak else ", ")
        + f"{number_text(peak * factor, 3)} {unit}."
    ]
    if has_field:
        noise = noise_of(["Q", "U"])
        vectors = [
            [images.sel(polarization=label).values for label in ("Q", "U")]
            for images in (known_sky, restored, error)
        ]
        rows.append(
            {
                "name": "Linear polarization",
                "known_sky": np.hypot(*vectors[0]),
                "restored": np.hypot(*vectors[1]),
                "error": np.hypot(*vectors[2]),
                "stretch": "asinh",
                **noise_and_scale(noise),
                "electric_field": [
                    (*vector, None if comparison.noise is None else noise)
                    for vector in vectors[:2]
                ],
            }
        )
        explanation.append(
            "Linear polarization: F is the length of the difference of the two vectors "
            "(Q, U), divided by the same peak."
        )
    shown = [names.get(label, label).lower() if names else label for label in stokes]
    if has_field:
        shown.append("linear polarization")
    planes = f"{', '.join(shown[:-1])} and {shown[-1]}" if len(shown) > 1 else shown[0]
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
        f"Grey: not compared, the primary beam is below {comparison.primary_beam_limit:g}.",
        **places,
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
    from astroviper.processing_functions.image_analysis.known_sky_comparison import (
        error_of_angular_scales,
    )

    region = {
        axis: slice(
            max(0, pixels.start - (pixels.stop - pixels.start) // 2),
            pixels.stop + (pixels.stop - pixels.start) // 2,
        )
        for axis, pixels in view.region.items()
    }
    part = planes.isel(region)
    compared = part["COMPARED"]
    known_sky = part["KNOWN_SKY"].where(compared)
    difference = (part["RESTORED"] - part["KNOWN_SKY"]).where(compared)
    curves = []
    for label in comparison.stokes:
        plane = known_sky.sel(polarization=label).values
        if not np.nanmax(np.abs(plane), initial=0.0) > 1e-6 * float(planes["PEAK"]):
            continue
        scale, ratio = error_of_angular_scales(
            difference.sel(polarization=label).values,
            plane,
            comparison.cell_size,
            0.8 * comparison.beam_width(channel),
            **comparison.fft,
        )
        curves.append((label, scale, ratio))
    if not curves or min(len(scale) for _, scale, _ in curves) < 3:
        return
    document.figure(
        plot_error_of_angular_scales(
            curves,
            "Error of the restored image at each angular scale"
            + (f": {_lower(view.title)}" if view.name else ""),
            f"{channel_text(channel, comparison.frequency)}. {comparison.restored_name}.",
            "Rms of the difference (restored image \N{MINUS SIGN} true sky with the beam) "
            "divided by the rms of the true sky with the beam, in rings of the uv plane; "
            "the angular scale is one over the distance from the centre of the uv plane "
            "in wavelengths.",
            comparison.beam(channel),
            shortest_baseline
            and shortest_baseline * comparison.frequency[channel] / speed_of_light,
        ),
        "true_sky_comparison_scales",
    )


def _add_source_fluxes(document, comparison, planes, channel, places):
    """The fluxes of the brightest compact sources of the known sky at their ``places``,
    the pixels of :func:`_compact_sources`."""
    import pandas as pd

    from astroviper.distributed_applications.reports.figure_style import (
        angle_unit,
        brightness_unit,
        part_unit,
    )
    from astroviper.distributed_applications.reports.report_plots import (
        plot_source_fluxes,
    )

    if not len(places):
        return
    stokes = comparison.stokes[comparison._first_plane]
    known, restored = (
        planes[name].sel(polarization=stokes).values
        for name in ("KNOWN_SKY", "RESTORED")
    )
    pixels = tuple(places.T)
    noise = comparison.noise_of(channel, [stokes])
    noise = noise.values[pixels] if np.ndim(noise) else np.full(len(places), noise)
    true, measured = known[pixels].astype(float), restored[pixels].astype(float)
    where = channel_text(channel, comparison.frequency)
    subtitle = f"{_plane_name(stokes)}. {where}. {comparison.restored_name}."
    if len(places) >= 3:
        document.figure(
            plot_source_fluxes(
                true,
                measured,
                noise,
                f"Fluxes of the {len(places)} brightest compact sources of the true sky",
                subtitle,
                "The flux of a compact source is the brightness of the image at its "
                "place, with everything around it that the beam holds."
                + (
                    " Bars: noise of the image there."
                    if np.isfinite(noise).any()
                    else ""
                )
                + " Dashed: the true flux.",
            ),
            "true_sky_comparison_sources",
        )
    factor, unit = brightness_unit(true[0], "Jy")
    angle, angle_factor = angle_unit(comparison.beam_width(channel), beam=True)
    listed = slice(0, MAX_LISTED_SOURCES)
    difference = measured - true
    part_factor, part = part_unit(np.max(np.abs(difference / true)[listed]))
    table = pd.DataFrame(
        {
            f"to the east ({angle})": comparison.l[pixels[0]][listed] * angle_factor,
            f"to the north ({angle})": comparison.m[pixels[1]][listed] * angle_factor,
            f"true flux ({unit})": true[listed] * factor,
            f"measured flux ({unit})": measured[listed] * factor,
            f"difference / true flux ({part})": part_factor
            * (difference / true)[listed],
            "difference / noise": (difference / noise)[listed],
        },
        index=pd.RangeIndex(1, len(true[listed]) + 1, name="source"),
    )
    document.table(
        table,
        caption="The brightest compact sources of the true sky: offsets from the centre "
        "of the image, and the brightness of the true sky with the beam and of the "
        f"restored image there. {subtitle}",
    )


def _add_known_sky_tables(document, comparison, planes, part, channel, view):
    """The numbers of a view, a row for each plane.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    comparison : KnownSkyComparison
    planes : xarray.Dataset
        The comparison with the pixels that the errors are taken over.
    part : xarray.Dataset
        The comparison with the pixels that the figures show, for the fluxes.
    channel : int
    view : _View
    """
    import pandas as pd

    from astroviper.distributed_applications.reports.figure_style import (
        brightness_unit,
        part_unit,
    )
    from astroviper.processing_functions.image_analysis.known_sky_comparison import (
        known_sky_error_statistics,
        polarization_angle_error,
    )

    statistics = known_sky_error_statistics(planes)
    names = [str(name) for name in statistics["polarization"].values]
    index = pd.Index(names, name="plane")
    where = f"{channel_text(channel, comparison.frequency)}."
    peak = float(planes["PEAK"])

    def noise_of(labels):
        noise = comparison.noise_of(channel, labels)
        same_pixels = np.ndim(noise) == 0 or noise.sizes == planes["COMPARED"].sizes
        return noise if same_pixels else noise.isel(view.region)

    def add(columns, caption):
        columns = {
            name: values
            for name, values in columns.items()
            if np.isfinite(values).any()
        }
        document.table(pd.DataFrame(columns, index=index), caption=f"{caption} {where}")

    factor, unit = brightness_unit(peak)
    unit = unit.replace(" per ", "/")
    columns = {
        f"peak of the true sky with the beam ({unit})": factor
        * statistics["PEAK_KNOWN_SKY"].values,
        f"peak of the restored image ({unit})": factor
        * statistics["PEAK_RESTORED"].values,
    }
    noise = [_rms(noise_of([label])) for label in comparison.stokes]
    n_more = len(names) - len(noise)
    parts = {
        "largest |F|": statistics["LARGEST_ERROR"].values,
        "rms of F": statistics["RMS_ERROR"].values,
        "noise / peak": np.array(noise + n_more * [np.nan]) / peak,
    }
    if "LARGEST_MODEL_ERROR" in statistics:
        parts["model alone, largest error"] = statistics["LARGEST_MODEL_ERROR"].values
        parts["model alone, rms error"] = statistics["RMS_MODEL_ERROR"].values
    factor, unit = part_unit(float(statistics["LARGEST_ERROR"].max()))
    columns |= {f"{name} ({unit})": factor * values for name, values in parts.items()}
    add(
        columns,
        "F = (restored image \N{MINUS SIGN} true sky with the beam) / peak; the peak is "
        f"the largest value of the true sky with the beam in {_peak_name(comparison)} in "
        f"{'this region' if view.own_peak else 'the image'}. The error of the model alone "
        "is (model \N{MINUS SIGN} true sky) with the beam / peak: the residual with its "
        "noise is left out. Of all compared pixels of "
        f"{'this region' if view.name else 'the image'}.",
    )

    known, restored = (
        np.append(
            comparison.flux(part[name].where(part["COMPARED"]), channel).values,
            n_more * [np.nan],
        )
        for name in ("KNOWN_SKY", "RESTORED")
    )
    noise = [
        comparison.noise_of_flux(channel, [label], view.region, part["COMPARED"])
        for label in comparison.stokes
    ]
    factor, unit = brightness_unit(np.nanmax(np.abs(known)), "Jy")
    angle = np.full(len(names), np.nan)
    if n_more and comparison.noise is not None:
        error, _ = polarization_angle_error(
            planes, noise_of(["Q", "U"]), BRIGHT_TIMES_NOISE
        )
        angle[-1] = np.degrees(float(error))
    # A plane without flux has no relative error.
    has_flux = np.abs(known) > 1e-3 * np.nanmax(np.abs(known), initial=0.0)
    difference = np.full(len(names), np.nan)
    np.divide(restored - known, known, out=difference, where=has_flux)
    part_factor, part_name = part_unit(np.nanmax(np.abs(difference), initial=0.0))
    caption = "Fluxes of the region that the figures show."
    if np.isfinite(noise).any():
        caption += (
            " The noise of a flux is that of the image times the root of the number of "
            "beams in the region."
        )
    if np.isfinite(angle).any():
        caption += (
            " The angle of the linear polarization is compared where the true sky is "
            f"brighter than {BRIGHT_TIMES_NOISE:g} times the noise."
        )
    add(
        {
            f"true flux ({unit})": factor * known,
            f"flux in the restored image ({unit})": factor * restored,
            f"noise of the flux ({unit})": factor * np.array(noise + n_more * [np.nan]),
            f"difference / true flux ({part_name})": part_factor * difference,
            "rms error of the angle (degrees)": angle,
        },
        caption,
    )


def _add_known_sky_channels(document, comparison):
    """The errors of all channels, for an image with more than two of them."""
    import pandas as pd

    from astroviper.distributed_applications.reports.figure_style import part_unit
    from astroviper.distributed_applications.reports.report_plots import (
        plot_known_sky_errors,
    )

    statistics = comparison.statistics.sel(polarization=comparison.stokes)
    channels = statistics["channel"].values
    if len(channels) < MIN_CHANNELS_IN_FIGURES:
        return
    statistics = statistics.transpose("frequency", "polarization")
    peak = statistics["PEAK"].values[:, np.newaxis]
    numbers = [
        statistics["LARGEST_ERROR"].values,
        statistics["RMS_ERROR"].values,
        statistics["NOISE"].values / peak,
    ]
    drawn = np.full(
        (len(numbers), len(comparison.frequency), len(comparison.stokes)), np.nan
    )
    drawn[:, channels] = numbers
    document.figure(
        plot_known_sky_errors(
            comparison.frequency,
            comparison.stokes,
            *drawn,
            "Error of each channel against the true sky",
            f"{comparison.restored_name}.",
            "F = (restored image \N{MINUS SIGN} true sky with the beam) / peak, with the "
            f"largest value of the channel in {_peak_name(comparison)} as the peak.",
        ),
        "true_sky_comparison_channels",
    )
    largest, rms, _ = (values[comparison.bright] for values in numbers)
    factor, unit = part_unit(largest.max())
    table = pd.DataFrame(
        {
            f"largest |F| ({unit})": factor * largest.max(axis=0),
            "in channel": channels[comparison.bright][largest.argmax(axis=0)],
            f"median rms of F ({unit})": factor * np.median(rms, axis=0),
            f"largest rms of F ({unit})": factor * rms.max(axis=0),
        },
        index=pd.Index(comparison.stokes, name="plane"),
    )
    if "LARGEST_MODEL_ERROR" in statistics:
        model = statistics["LARGEST_MODEL_ERROR"].values[comparison.bright]
        table[f"model alone, largest error ({unit})"] = factor * model.max(axis=0)
    bright = (
        ""
        if comparison.bright.all()
        else f" whose true sky is brighter than {BRIGHT_TIMES_NOISE:g} times the noise,"
    )
    document.table(
        table, caption=f"The {len(largest)} channels{bright} against the true sky."
    )
