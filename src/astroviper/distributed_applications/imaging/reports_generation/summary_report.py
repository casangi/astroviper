"""The first section of the reports of the imaging applications: what a reader must know
before he trusts the images, a picture, and a table in words."""

from __future__ import annotations

import numpy as np

from astroviper.distributed_applications.imaging.reports_generation.imaging_report import (
    MAX_CHANNELS_WITH_IMAGES,
    direction_text,
    draw_sky,
    shown_images,
    statistic_of,
    texts_with_noise,
)
from astroviper.distributed_applications.imaging.reports_generation.run_images import (
    CLEAR_TIMES_NOISE,
    LIKE_NOISE,
    and_text,
    channels_text,
    frequency_range_text,
    frequency_texts,
    plane_name,
    planes_text,
    sentence,
    times_noise_text,
)

# The part of the flux of a source in the residual from which on a reader is told of it.
_MUCH_IS_LEFT = 0.1
# The most sources that this sentence names.
_MAX_NAMED_SOURCES = 3
# So many fields have their names in the titles; of more there are the number and the ends.
_MAX_NAMED_FIELDS = 3
# A largest residual that is so many times the threshold of the run is told for data without
# noise: a plane may end a little above the threshold.
_ABOVE_THE_THRESHOLD = 1.2
# The part of the flux of a model outside of all sources from which on the table tells it.
_MUCH_IS_ELSEWHERE = 0.05


def add_summary(
    document, images, channel, sources, rows, name=None, problems=(), sentences=()
):
    """The first section of a report: the problems of the run, its result in a few
    sentences, one picture and a table in words.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    images : RunImages
    channel : int
        The channel of the picture.
    sources : Sources or None
        For the circles in the picture.
    rows : dict
        ``{group: [(quantity, value), ...]}``, all texts, as :func:`imaged_rows` and
        :func:`result_rows` give them. A row whose value is empty is left out.
    name : str, optional
        What was imaged (:func:`name_of_the_image`), for the title of the picture.
    problems : iterable of str, optional
        A paragraph that stands out for each of them (:func:`residual_problems`).
    sentences : iterable of str, optional
        Empty ones are left out.
    """
    import pandas as pd

    from astroviper.distributed_applications.reports.report import guarded

    document.section("Summary")
    for problem in problems:
        document.problem(problem)
    text = " ".join(filter(None, sentences))
    if text:
        document.text(text)

    def picture(document):
        title = f"{name}: the image" if name else "The image"
        if images.n_channels > 1 and images.axis == "frequency":
            title += " in the channel with the most flux"
        document.figure(draw_sky(images, channel, title, sources), "summary")

    if shown_images(images):
        guarded(document, "The picture of the summary", picture)
    table = [
        ("" if number else group, quantity, value)
        for group, entries in rows.items()
        for number, (quantity, value) in enumerate(
            entry for entry in entries if entry[1]
        )
    ]
    document.table(
        pd.DataFrame(table, columns=["", "quantity", "value"]).set_index(""),
        groups=True,
    )


# --------------------------------------------------------------------------------------
# What was imaged
# --------------------------------------------------------------------------------------


def name_of_the_image(images, run_input):
    """What the picture of a run shows, as ``"Field 3C147"``, ``"5 fields, C1 to C5"`` or
    ``"Mosaic of 5 fields, C1 to C5"``; ``None`` without the input.

    Parameters
    ----------
    images : RunImages
    run_input : RunInput or None
    """
    if run_input is None or not len(run_input.fields):
        return None
    names = _fields_text(run_input.fields)
    if images.phase_centers is not None:
        return f"Mosaic of {names}"
    if len(run_input.fields) > _MAX_NAMED_FIELDS:
        return names
    return f"{'Field' if len(run_input.fields) == 1 else 'Fields'} {names}"


def title_of_report(images, run_input):
    """What the run imaged, as ``"Image of J1506+8319: 2 channels at 2.5 and 3.5 GHz"``.

    Parameters
    ----------
    images : RunImages
    run_input : RunInput or None
        Without it the title has no field.
    """
    what = "Image" if images.phase_centers is None else "Mosaic"
    if run_input is not None:
        what += f" of {_fields_text(run_input.fields)}"
    if images.axis == "frequency":
        return f"{what}: {_channels_text(images)}"
    text = f"continuum at {frequency_texts(images.frequency, images.frequency)[0]} GHz"
    if images.n_channels > 1:
        text += f", {images.n_channels} Taylor terms"
    return f"{what}: {text}"


def imaged_rows(images, run_input, n_samples_used=None):
    """What was imaged, for the table of :func:`add_summary`.

    Parameters
    ----------
    images : RunImages
    run_input : RunInput or None
    n_samples_used : int, optional
        The visibilities that the run has gridded.
    """
    from astroviper.distributed_applications.imaging.reports_generation.mosaic_report import (
        phase_center_rows,
    )
    from astroviper.distributed_applications.reports.figure_style import (
        angle_unit,
        count_text,
        number_text,
    )

    rows = []
    if run_input is not None:
        rows += [
            (
                "Telescope",
                f"{run_input.telescope or 'not named'}, "
                f"{count_text(run_input.n_antennas, 'antennas')}",
            ),
            ("Field", _fields_text(run_input.fields)),
            *phase_center_rows(images),
            ("Time", _time_text(run_input)),
            ("Visibilities", _spectral_windows_text(run_input)),
            ("Data used", _data_used_text(run_input, n_samples_used)),
        ]
    cell_unit, cell_factor = angle_unit(images.cell_size, beam=True)
    size = np.array([len(images.l), len(images.m)])
    unit, factor = angle_unit(size.max() * images.cell_size)
    width, height = (number_text(n * images.cell_size * factor, 3) for n in size)
    centre = direction_text(images, [(0.0, 0.0)])[0]
    rows += [
        (
            "Planes of the image",
            f"{_channels_text(images)}; {planes_text(images.stokes)}",
        ),
        *_channels_without_data_row(images),
        (
            "Pixels",
            f"{size[0]} \N{MULTIPLICATION SIGN} {size[1]} of "
            f"{number_text(images.cell_size * cell_factor, 3)} {cell_unit}, "
            f"{width} \N{MULTIPLICATION SIGN} {height} {unit}",
        ),
        ("Centre", centre),
    ]
    return rows


def _channels_without_data_row(images):
    """The row of the channels in which nothing was imaged, if there are any; for Taylor
    terms, of the channels of the data."""
    channels, frequency = images.channels_without_data, images.frequency
    if images.data_has_weight is not None:
        channels = np.flatnonzero(~images.data_has_weight)
        frequency = images.data_frequency
    if not len(channels):
        return []
    text = channels_text(channels, frequency)
    return [("Channels without data", f"{len(channels)} of {len(frequency)}: {text}")]


def _fields_text(fields):
    """The names of a few fields, or the number of many."""
    if len(fields) <= _MAX_NAMED_FIELDS:
        return ", ".join(fields)
    return f"{len(fields)} fields, {fields[0]} to {fields[-1]}"


def _time_text(run_input):
    """When the data were observed, and for how long."""
    from astroviper.distributed_applications.reports.figure_style import (
        count_text,
        duration_text,
    )

    first, last = run_input.time_range
    text = time_range_text(first, last, with_duration=False)
    on = "source" if len(run_input.fields) == 1 else "fields"
    if run_input.time_on_source > 0:
        text += (
            f", {duration_text(run_input.time_on_source)} on the {on} in "
            f"{count_text(run_input.n_integrations, 'integrations')}"
        )
    return text


def _data_used_text(run_input, n_samples_used):
    """Which part of the visibilities was gridded; ``""`` if this is not known."""
    from astroviper.distributed_applications.reports.figure_style import part_text

    n_samples = run_input.n_samples
    if not n_samples_used or n_samples_used > n_samples:
        return ""
    if n_samples_used == n_samples:
        return f"all {n_samples:,} visibilities"
    # Rounded down: 99.99 % are not all.
    part = min(n_samples_used / n_samples, 0.999)
    return (
        f"{part_text(part, 3)} of the {n_samples:,} visibilities; the others are flagged, "
        "have no weight or lie outside of the channels of the image or of the uv grid"
    )


def time_range_text(first, last, with_duration=True):
    """``"2017-09-29 21:33 to 2017-09-30 03:36 UTC, 6.04 hours"`` for times in seconds from
    1970 on; without the time between them if not ``with_duration``.

    Parameters
    ----------
    first, last : float
    with_duration : bool, optional
    """
    from astropy.time import Time

    from astroviper.distributed_applications.reports.figure_style import duration_text

    start, end = (
        Time(value, format="unix", scale="utc").strftime("%Y-%m-%d %H:%M")
        for value in (first, last)
    )
    if start == end:
        return f"{start} UTC"
    if start[:10] == end[:10]:
        end = end[11:]
    text = f"{start} to {end} UTC"
    return f"{text}, {duration_text(last - first)}" if with_duration else text


def _spectral_windows_text(run_input):
    """The channels of the visibilities in words."""
    from astroviper.distributed_applications.reports.figure_style import (
        count_text,
        number_text,
    )

    windows = run_input.spectral_windows
    lowest = min(window[0] for window in windows)
    highest = max(window[1] for window in windows)
    n_channels = sum(window[2] for window in windows)
    widths = sorted({round(window[3], 3) for window in windows if window[3] > 0})
    # The digits that tell two channels apart.
    step = widths[0] if widths and highest > lowest else 0.0
    ends = frequency_texts([lowest, highest], [lowest, lowest + step, highest])
    text = f"{count_text(n_channels, 'channels')} at {' to '.join(dict.fromkeys(ends))} GHz"
    if len(widths) == 1:
        each = "each " if n_channels > 1 else ""
        text += f", {each}{number_text(widths[0] / 1e6)} MHz wide"
    if len(windows) > 1:
        text += f", in {len(windows)} spectral windows"
    return text


def _channels_text(images):
    """The channels of the image in words."""
    from astroviper.distributed_applications.reports.figure_style import count_text

    if images.axis != "frequency":
        terms = count_text(images.n_channels, "Taylor terms")
        reference = frequency_texts(images.frequency, images.frequency)[0]
        text = f"{terms} about the reference frequency {reference} GHz"
        if images.data_frequency is not None:
            text += f", of {frequency_range_text(images.frequency_with_data)}"
        return text
    if 1 < images.n_channels <= MAX_CHANNELS_WITH_IMAGES:
        places = frequency_texts(images.frequency, images.frequency)
        return f"{len(places)} channels at {and_text(places)} GHz"
    return frequency_range_text(images.frequency)


# --------------------------------------------------------------------------------------
# The result
# --------------------------------------------------------------------------------------


def _values_text(labels, values, unit="Jy/beam", digits=3):
    """``"I 22.2, Q 15.5, U 15.4 µJy per beam"``: a value for each Stokes plane, ``""``
    without a finite one. One that is much smaller than the others has a unit of its own:
    ``"I 3.97, Q 0.35 Jy, V 89 µJy"``."""
    from astroviper.distributed_applications.reports.figure_style import (
        brightness_unit,
        number_text,
    )

    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if not finite.size:
        return ""
    common = brightness_unit(np.abs(finite).max(), unit)
    units = [
        brightness_unit(abs(value), unit)
        if 0.0 < abs(value * common[0]) < 1e-3
        else common
        for value in values
    ]
    texts = []
    for label, value, own, following in zip(
        labels, values, units, [*units[1:], None], strict=True
    ):
        number = "not known"
        if np.isfinite(value):
            number = number_text(value * own[0], digits)
        # Neighbours with the same unit have it once, behind the last one.
        texts.append(f"{label} {number}" + ("" if own == following else f" {own[1]}"))
    return ", ".join(texts)


def result_rows(images, channel, statistics, sources=None, given_beam=False):
    """The numbers of the image in the channel with the most flux, for the table of
    :func:`add_summary`.

    Parameters
    ----------
    images : RunImages
    channel : int
    statistics : dict
        ``return_dict["image_statistics"]`` of the run.
    sources : Sources, optional
        Those of this channel.
    given_beam : bool, optional
        Whether the caller of the run gave the restoring beam.
    """
    from astroviper.distributed_applications.imaging.reports_generation.mosaic_report import (
        area_rows,
    )

    rows = []
    if images.n_channels > 1:
        kind = f"{sentence(images.axis_name)} of these numbers"
        rows.append((kind, images.channel_text(channel)))
    rows.append(("Restoring beam", _beams_text(images, channel, given_beam)))
    for quantity, name in (
        ("Noise of the residual", "mad_sigma"),
        ("Noise that the weights give", "sensitivity"),
    ):
        values = statistic_of(statistics, "sky_residual", name, channel)
        if values is None:
            continue
        text = _values_text(images.stokes, np.abs(values))
        if name == "mad_sigma":
            if images.noise_model is not None:
                text += ", of the residual of the fitted Taylor terms"
            if images.pixels_of_noise:
                text += f", {images.pixels_of_noise}"
            if images.is_without_noise:
                quantity = "Rms of the residual"
                text += ": what the deconvolution left, the data have no noise"
        rows.append((quantity, text))
        if name == "mad_sigma" and not images.is_without_noise:
            rows.append(
                ("Noise of the restored image", _own_noise_text(images, channel))
            )
    rows += [
        ("Largest residual", _residual_text(images, channel, statistics)),
        ("Left in the residual", _left_text(images.left_in_residual(sources), images)),
        *area_rows(images, channel),
        ("Peak of the image", _peaks_text(images, channel)),
        ("Dynamic range", _dynamic_range_text(images, channel)),
        ("Flux of the model", _model_text(images, channel)),
    ]
    return rows


def _beams_text(images, channel, given_beam):
    """The restoring beam of a channel, or the range of those of all channels; ``""``
    without one."""
    from astroviper.distributed_applications.reports.figure_style import beam_text

    if images.beams is None or not np.isfinite(images.beam(channel)).all():
        return ""
    source = "given to the run" if given_beam else "fit of the point spread function"
    beams = images.beams_of_channels
    known = np.flatnonzero((beams[:, :2] > 0).all(axis=1))
    size = np.sqrt(np.prod(beams[known, :2], axis=1))
    ends = known[[size.argmax(), size.argmin()]]
    if images.beams_are_the_same:
        return f"{beam_text(images.beam(channel))} ({source})"
    texts = [
        f"{beam_text(beams[k])} in {images.channels_text([k])}" for k in sorted(ends)
    ]
    return f"{' to '.join(texts)} ({source})"


def _own_noise_text(images, channel):
    """The noise of the restored image if it is another one than that of the residual, in
    words; ``""`` if both are the same or if there is no such image."""
    if images.restored not in images.images:
        return ""
    if not images.has_own_noise(channel):
        return images.why_noise_is_unknown(channel)
    noise = [images.noise_of_restored(channel, [label]) for label in images.stokes]
    text = _values_text(images.stokes, np.array(noise))
    return (
        f"{text}: that of the residual at the restoring beam"
        f"{', before the correction for the primary beam' if images.corrected else ''}"
    )


def _residual_text(images, channel, statistics):
    """The largest value of the residual of each plane, also as a multiple of the noise."""
    from astroviper.distributed_applications.reports.figure_style import number_text

    values = statistic_of(statistics, "sky_residual", "peak", channel)
    if values is None:
        return ""
    where = "in the whole image"
    if statistics["sky_residual"].attrs.get("pixels_source") is not None:
        where = images.pixels_of_noise
    text = f"{_values_text(images.stokes, values)} {where}"
    noise = np.array(
        [images.noise_of_residual(channel, [label]) for label in images.stokes]
    )
    if not (noise > 0).all() or images.is_without_noise:
        return text
    times_noise, of_what = np.abs(values) / noise, "the noise"
    if images.noise_model is not None:
        # The noise is not the same at all pixels.
        times_noise = [
            np.nanmax(np.abs(images.residual_in_noise(channel, label)))
            for label in images.stokes
        ]
        of_what = "the noise at a pixel"
    times = ", ".join(number_text(value, 2) for value in times_noise)
    return f"{text}: {times} \N{MULTIPLICATION SIGN} {of_what}"


def _left_text(left, images):
    """What the residual holds of the flux of the sources: a part with its flux for each
    plane that has flux there, and the limit of a plane in which this is no more than noise."""
    from astroviper.distributed_applications.reports.figure_style import (
        brightness_unit,
        number_text,
        part_text,
    )

    if left is None:
        return ""
    flux, totals, noise = left.of_planes()
    has_flux = np.isfinite(totals)
    is_clear = has_flux & (np.abs(flux) > CLEAR_TIMES_NOISE * noise)
    texts, limits = [], []
    values, unit = texts_with_noise(
        np.where(is_clear, flux, np.nan),
        np.full(len(noise), np.nan) if images.is_without_noise else noise,
        "Jy",
    )
    for index, label in enumerate(images.stokes):
        if is_clear[index]:
            part = part_text(flux[index] / totals[index])
            texts.append(f"{label} {part} ({values[index]} {unit})")
        elif has_flux[index]:
            limits.append((label, CLEAR_TIMES_NOISE * noise[index], totals[index]))
    if limits:
        factor, unit = brightness_unit(max(limit for _, limit, _ in limits), "Jy")
        of_noise = f"{CLEAR_TIMES_NOISE:g} \N{MULTIPLICATION SIGN} its noise"
        texts += [
            f"{label} less than {part_text(limit / total)} "
            f"({number_text(limit * factor, 2)} {unit}{f', {of_noise}' * (not number)})"
            for number, (label, limit, total) in enumerate(limits)
        ]
    return f"of the flux in the sources {', '.join(texts)}" if texts else ""


def _peaks_text(images, channel):
    """The brightest pixel of each plane of the restored image that is no noise, with its
    error."""
    if images.restored not in images.images:
        return ""
    peaks, errors = [], []
    n_pixels = np.full((1, len(images.stokes)), len(images.l) * len(images.m))
    limit = images.limit_of_noise(n_pixels, [channel])
    for label in images.stokes:
        plane = images.planes(images.restored, channel, label).values
        noise = images.noise_of(channel, [label])
        noise = np.broadcast_to(np.asarray(noise, dtype=plane.dtype), plane.shape)
        faintest = noise
        if images.why_noise_is_unknown(channel):
            faintest = np.asarray(images.depth_of(channel, [label]), plane.dtype)
        # For data without noise the comparison is false: all pixels.
        size = np.where(np.abs(plane) < limit * faintest, np.nan, plane)
        size = np.abs(size)
        if not np.nanmax(size, initial=0.0) > 0:
            peaks.append(np.nan)
            errors.append(np.nan)
            continue
        pixel = np.unravel_index(np.nanargmax(size), size.shape)
        peaks.append(float(plane[pixel]))
        errors.append(float(noise[pixel]))
    is_peak = np.isfinite(peaks)
    faint = [
        label
        for label, is_known in zip(images.stokes, is_peak, strict=True)
        if not is_known
    ]
    no_source = f"no source above {times_noise_text(limit)}"
    if images.why_noise_is_unknown(channel):
        no_source += " of the residual"
    if not is_peak.any():
        return no_source
    values, unit = texts_with_noise(peaks, errors)
    texts = [
        f"{label} {value}"
        for label, peak, value in zip(images.stokes, peaks, values, strict=True)
        if np.isfinite(peak)
    ]
    text = f"{', '.join(texts)} {unit}"
    if faint:
        text += f"; {no_source} in {planes_text(faint)}"
    return f"{text}; {'' if images.corrected else 'not '}corrected for the primary beam"


def _dynamic_range_text(images, channel):
    """The peak of the first plane divided by the noise, ``""`` without one of them."""
    from astroviper.distributed_applications.reports.figure_style import power_text

    # The noise is that of an image that is not corrected for the primary beam.
    first = images.first_plane
    noise = images.noise_for_limits(channel, [images.stokes[first]])
    if images.restored not in images.images or not noise > 0:
        return ""
    plane = images.apparent(channel, images.stokes[first])
    # The brightest pixel of a plane like Stokes Q can be below 0.
    peak = float((np.abs(plane) if images.first_is_signed else plane).max())
    text = f"the peak of {plane_name(images.stokes[first])}"
    if images.corrected:
        text += " before this correction"
    of_image = "restored image" if images.has_own_noise(channel) else "residual"
    what = "rms" if images.is_without_noise else "noise"
    ratio = power_text(f"{peak / noise:.3g}")
    return f"{ratio}, {text} divided by the {what} of the {of_image}"


def _model_text(images, channel):
    """The flux of the model in the sources of each plane, and that which lies in none."""
    from astroviper.distributed_applications.reports.figure_style import brightness_unit

    parts = images.model_in_sources(channel)
    if not parts:
        return ""
    flux = [found.on_the_sky for found in parts.values()]
    text = f"in the sources {_values_text(images.stokes, flux, 'Jy')}"
    if "PRIMARY_BEAM" in images.images:
        text += ", corrected for the primary beam"
    elsewhere = []
    for label, found in parts.items():
        is_much = found.elsewhere > _MUCH_IS_ELSEWHERE * found.flux
        if is_much and found.elsewhere > 2 * CLEAR_TIMES_NOISE * found.noise:
            factor, unit = brightness_unit(found.elsewhere, "Jy")
            elsewhere.append(f"{found.elsewhere * factor:.3g} {unit} of {label}")
    if elsewhere:
        text += (
            f". {and_text(elsewhere)} were cleaned where no source is: noise, or emission "
            "that is fainter than the noise of one beam"
        )
    return text


# --------------------------------------------------------------------------------------
# The first sentences
# --------------------------------------------------------------------------------------


def noise_sentence(images, channel, largest, threshold=None):
    """The noise of the residual and its ratio to that of the weights, the largest residual
    of all planes, and the noise of the restored image if it is another one; ``""`` if the
    noise is not known.

    Parameters
    ----------
    images : RunImages
    channel : int
    largest : LargestResidual or None
    threshold : float, optional
        Down to which the run deconvolved the plane with the largest residual, in Jy/beam:
        told for data without noise.
    """
    from astroviper.distributed_applications.reports.figure_style import (
        brightness_text,
        number_text,
    )

    first = images.first_plane
    label = images.stokes[first]
    noise = images.noise_of_residual(channel, [label])
    if not noise > 0:
        return ""
    is_own = images.has_own_noise(channel)
    why_unknown = images.why_noise_is_unknown(channel)
    ratio = images.times_noise_of_weights[channel, first]
    n_planes = images.n_channels * len(images.stokes)
    of_planes = "" if n_planes == 1 else f" of all {n_planes} planes"
    before = " before the correction for the primary beam" * images.corrected
    if images.is_without_noise:
        text = (
            f"{images.text_without_noise} What the deconvolution left in the residual, "
            f"called noise below, has an rms of {brightness_text(noise)} in "
            f"{plane_name(label)}"
        )
        if np.isfinite(ratio):
            text += f", {number_text(ratio, 2)} times the noise that the weights give"
        if largest is not None:
            size = brightness_text(abs(largest.brightness))
            text += f"; the largest residual{of_planes} is {size}"
            if threshold:
                text += f", the threshold of the run {brightness_text(threshold)}"
        return f"{text}."
    of_what = plane_name(label)
    if is_own or why_unknown:
        of_what = f"the residual in {of_what}"
    text = f"The noise of {of_what} is {brightness_text(noise)}"
    if not (is_own or why_unknown):
        text += before
    if abs(ratio - 1) < 0.05:
        text += ", that which the weights give"
    elif np.isfinite(ratio):
        text += f", {number_text(ratio, 3)} times that which the weights give"
    if largest is not None:
        text += f"; the largest residual{of_planes} is {times_noise_text(largest.times_noise)}"
        if largest.n_planes == 0:
            text += ", which noise alone can reach"
    if is_own:
        of_restored = images.noise_of_restored(channel, [label])
        text += (
            f"; the restored image has a noise of {brightness_text(of_restored)}{before} at "
            "the given beam"
        )
    if why_unknown:
        text += ". The noise of the restored image is not known: its errors cannot be judged"
    return f"{text}."


def residual_problems(images, sources, largest, mask=None, threshold=None):
    """What the residual holds beside the noise: sentences for the notes at the start of
    the report.

    Parameters
    ----------
    images : RunImages
    sources : Sources or None
    largest : LargestResidual or None
    mask : callable, optional
        ``mask(channel, stokes)`` gives the clean mask of a plane as a bool array ``[n_l,
        n_m]``, or ``None`` without one.
    threshold : float, optional
        As for :func:`noise_sentence`.

    Returns
    -------
    list of str
    """
    found = [
        _largest_residual_text(images, largest, mask, threshold),
        _much_is_left_text(images, sources),
    ]
    return [text for text in found if text]


def _largest_residual_text(images, largest, mask, threshold=None):
    """Where the largest residual lies, if it is no peak of the noise, and why it was not
    deconvolved; for data without noise, only if it is above the threshold of the run."""
    from astroviper.distributed_applications.reports.figure_style import (
        brightness_text,
        number_text,
    )

    if largest is None or not largest.n_planes:
        return ""
    n_planes = images.n_channels * len(images.stokes)
    l_pixel, m_pixel = largest.pixel
    where = (
        f"in {plane_name(largest.stokes)}, "
        f"{images.place_text(images.l[l_pixel], images.m[m_pixel])}"
    )
    size = brightness_text(largest.brightness)
    planes = "" if n_planes == 1 else f" in {largest.n_planes} of {n_planes} planes"
    text = (
        f"The residual is above {times_noise_text(largest.limit)}{planes}. Its largest "
        f"value is {size} = {times_noise_text(largest.times_noise)} {where}"
    )
    if images.is_without_noise:
        ratio = abs(largest.brightness) / threshold if threshold else 0.0
        if ratio < _ABOVE_THE_THRESHOLD:
            return ""
        text = (
            f"The largest value of the residual is {size}, {number_text(ratio, 2)} times "
            f"the threshold of the run, {where}"
        )
    if images.n_channels > 1:
        text += images.in_channel(largest.channel)
    if "PRIMARY_BEAM" in images.images:
        level = images.planes("PRIMARY_BEAM", largest.channel, images.stokes[0])
        level = level.values[largest.pixel]
        if not level >= images.primary_beam_limit:
            text += f", where the primary beam is {number_text(level, 2)}"
    mask = None if mask is None else mask(largest.channel, largest.stokes)
    is_inside = mask is None or bool(mask[largest.pixel])
    if mask is not None:
        text += f", {'inside' if is_inside else 'outside'} of the clean mask"
    if largest.times_noise < largest.limit + LIKE_NOISE:
        return (
            f"{text}: a rare peak of the noise, emission that was not deconvolved, or an "
            "error of the calibration."
        )
    if threshold and is_inside and abs(largest.brightness) <= threshold:
        return (
            f"{text}: the run deconvolved down to its threshold, "
            f"{brightness_text(threshold)}, and left what is fainter."
        )
    return f"{text}: emission that was not deconvolved, or an error of the calibration."


def _much_is_left_text(images, sources):
    """The sources of which the residual holds much flux."""
    from astroviper.distributed_applications.reports.figure_style import part_text

    left = images.left_in_residual(sources)
    if left is None:
        return ""
    is_clear = np.minimum(np.abs(left.left), np.abs(left.flux)) > (
        CLEAR_TIMES_NOISE * left.noise
    )
    part = np.full(left.flux.shape, np.nan)
    np.divide(left.left, left.flux, out=part, where=is_clear)
    part[~(part > _MUCH_IS_LEFT)] = np.nan
    chosen = np.flatnonzero(np.isfinite(part).any(axis=1))
    if not len(chosen):
        return ""
    texts = []
    for source in chosen[:_MAX_NAMED_SOURCES]:
        parts = [
            f"{part_text(value)} of {label}"
            for label, value in zip(images.stokes, part[source], strict=True)
            if np.isfinite(value)
        ]
        texts.append(f"source {source + 1} ({', '.join(parts)})")
    others = len(chosen) - _MAX_NAMED_SOURCES
    if others > 0:
        texts.append(f"{others} other source{'s' if others > 1 else ''}")
    return (
        f"The residual still holds much of the flux of {and_text(texts)}. The restored "
        "image has this flux with the sidelobes of the point spread function."
    )
