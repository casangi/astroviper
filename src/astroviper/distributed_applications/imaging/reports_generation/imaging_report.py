"""Sections of the reports that the imaging applications share: the summary, the images,
their brightest sources and their quality.

A section takes the images as
:class:`~astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages`
and does not know the application, which opens the images and puts the sections together.
"""

from __future__ import annotations

import numpy as np

from astroviper.distributed_applications.imaging.reports_generation.run_images import (
    MAX_SOURCES,
    SOURCE_TIMES_NOISE,
    and_text,
    channels_text,
    plane_name,
    sentence,
    span_text,
)

# With at most so many channels each of them has its images.
MAX_CHANNELS_WITH_IMAGES = 4
# With at most so many channels the numbers of a channel are rows of a table; with more,
# a figure shows them against the frequency.
MAX_CHANNELS_IN_TABLES = 3
# At most this many rows of the table of the beams; beyond it, the statistics over the
# channels.
MAX_BEAM_ROWS = 32
# A region with the emission gets pictures of its own if it is smaller than this part of
# the image, at least so many beams wide, and holds what is above this part of the peak.
MAX_PART_OF_REGION = 0.25
_LEVEL_OF_EMISSION = 0.01
# The polarization of a source is given where the linear polarization is above so many
# times its noise.
POLARIZED_TIMES_NOISE = 5.0
# The cut-out of a source: at least this many beams on either side of its middle, at least
# this many pixels, and at most so many beams.
_ZOOM_BEAMS = 3.0
_ZOOM_PIXELS = 8
_MAX_ZOOM_BEAMS = 40.0
# The coverage of the uv plane of Taylor terms is drawn at most at so many frequencies.
_MAX_UV_CHANNELS = 16
# The sources of one figure of cut-outs.
SOURCES_PER_FIGURE = 4

_ARCSEC = 180.0 / np.pi * 3600.0
# Units of a duration: their names, seconds, and the smallest number that is written in
# them.
_DURATIONS = (
    ("years", 365.25 * 86400.0, 2.0),
    ("days", 86400.0, 2.0),
    ("hours", 3600.0, 1.0),
    ("minutes", 60.0, 0.0),
)

# --------------------------------------------------------------------------------------
# Pictures of a channel
# --------------------------------------------------------------------------------------


def _noise_or_none(noise):
    """A noise for a scale of colors: ``None`` if it is not known."""
    return float(noise) if np.isfinite(noise) and noise > 0 else None


def emission_region(images, channel):
    """The part of a channel that holds the brightest emission, as ``{"l": slice, "m":
    slice}``, or ``None`` if it is not much smaller than the image. All Taylor terms have
    that of term 0."""
    if images.axis == "taylor_term":
        channel = 0
    if channel not in images.regions:
        images.regions[channel] = _find_emission_region(images, channel)
    return images.regions[channel]


def _find_emission_region(images, channel):
    """The search of :func:`emission_region`."""
    from astroviper.processing_functions.image_analysis.known_sky_comparison import (
        region_of_emission,
    )

    if images.beams is None or not np.isfinite(images.beam_width(channel)):
        return None
    if images.restored not in images.images:
        return None
    brightness = np.abs(images.apparent(channel))
    if "PRIMARY_BEAM" in images.images:
        brightness = brightness.where(images.primary_beam(channel) > 0)
    brightness = brightness.max("polarization").fillna(0.0).values
    peak = float(brightness.max())
    if not peak > 0:
        return None
    # Noise is no emission.
    noise = np.nan_to_num(images.noise_of_residual(channel, images.stokes))
    region = region_of_emission(
        brightness,
        images.beam_width(channel) / images.cell_size,
        level=min(max(_LEVEL_OF_EMISSION, 5.0 * noise / peak), 0.5),
    )
    part = np.prod([axis.stop - axis.start for axis in region]) / brightness.size
    if part >= MAX_PART_OF_REGION:
        return None
    return dict(zip(("l", "m"), region, strict=True))


def _circles_of(images, sources):
    """The brightest sources as circles with numbers, and the sentence on them."""
    if sources is None or not len(sources.places):
        return [], None
    marks = [
        (images.l[place[0]], images.m[place[1]], str(number))
        for number, place in enumerate(sources.places, start=1)
    ]
    return marks, "Circles with numbers: the brightest sources."


def draw_sky(images, channel, title, sources=None):
    """The picture of a channel: the total intensity and the linear polarization with the
    direction of the electric field, or, without Stokes Q and U, the restored image and
    the residual; the whole image, and below it the region with the brightest emission if
    this is small.

    Parameters
    ----------
    images : RunImages
    channel : int
    title : str
    sources : Sources, optional
        For circles with numbers in the whole image.

    Returns
    -------
    matplotlib.figure.Figure
    """
    from astroviper.distributed_applications.reports.report_plots import (
        plot_image_rows,
    )

    region = emission_region(images, channel)
    marks, explanation = _circles_of(images, sources)
    has_field = {"Q", "U"} <= set(images.stokes) and images.restored in images.images
    panels = (_field_panels if has_field else _first_plane_panels)(images, channel)
    rows = [
        {
            "l": images.l,
            "m": images.m,
            "panels": [{**panels[0], "marks": marks}, *panels[1:]],
        }
    ]
    if region is not None:
        rows[0]["name"] = "The whole image"
        rows.append(
            {
                "name": "The brightest emission",
                "l": images.l[region["l"]],
                "m": images.m[region["m"]],
                "panels": [_part_of_panel(panel, region) for panel in panels],
            }
        )
    return plot_image_rows(
        rows,
        title,
        subtitle_of(images, sentence(images.channel_text(channel))),
        explanation,
        _beam_or_none(images, channel),
    )


def subtitle_of(images, text):
    """``text``, with a sentence on the restored image if there is one."""
    return f"{text}. {images.restored_name}." if images.restored_name else text


def _explanation(images, channel):
    """What a Taylor term is, for the figure of its images; ``None`` for a channel."""
    if images.axis == "frequency":
        return None
    if images.n_channels == 1:
        return "The brightness is the mean of the channels, weighted as their visibilities."
    return (
        "Taylor term 0 is the brightness at the reference frequency.",
        "Taylor term 1 is the brightness at the reference frequency times the spectral "
        "index.",
        "The Taylor terms from 2 on describe the curvature of the spectrum.",
    )[min(channel, 2)]


def _beam_or_none(images, channel):
    """The beam of a channel for a figure."""
    if images.beams is None:
        return None
    beam = images.beam(channel)
    return beam if np.isfinite(beam).all() else None


def _part_of_panel(panel, region):
    """A panel with the pixels of a region only. Its scale is that of the whole image."""
    part = {**panel, "plane": panel["plane"].isel(region)}
    if panel.get("electric_field") is not None:
        # The noise is a number, or an image if it is not the same at all places.
        part["electric_field"] = tuple(
            plane.isel(region) if np.ndim(plane) else plane
            for plane in panel["electric_field"]
        )
    return part


def _field_panels(images, channel):
    """The panels of the total intensity and of the linear polarization of a channel."""
    planes = images.planes(images.restored, channel)
    first = planes.isel(polarization=images.first_plane)
    stokes_q, stokes_u = (planes.sel(polarization=label) for label in "QU")
    noise = images.noise_of_residual(channel, [images.stokes[images.first_plane]])
    polarized_noise = images.noise_of_residual(channel, ["Q", "U"])
    at_pixels = images.noise_of(channel, ["Q", "U"])
    field = (
        stokes_q,
        stokes_u,
        None if not np.isfinite(polarized_noise) else at_pixels,
    )
    return [
        {
            "plane": first,
            "title": "Total intensity (Stokes I)",
            "stretch": "asinh",
            "noise": _noise_or_none(noise),
            "electric_field": field,
        },
        {
            "plane": np.hypot(stokes_q, stokes_u),
            "title": "Linear polarization",
            "stretch": "asinh",
            "noise": _noise_or_none(polarized_noise),
            "electric_field": field,
        },
    ]


# What the images of a run are: {variable: (title, quantity, unit)}.
_IMAGES = {
    "SKY_RESTORED_PRIMARY_BEAM_CORRECTED": ("Restored image", "Brightness", "Jy/beam"),
    "SKY_RESTORED": ("Restored image", "Brightness", "Jy/beam"),
    "SKY_RESIDUAL": ("Residual", "Brightness", "Jy/beam"),
    "SKY_MODEL": ("Model", "Flux", "Jy/pixel"),
}


# What writes an image that a run may have left out.
_KEPT_BY = {
    "SKY_RESIDUAL": "the residual (sky_residual)",
    "SKY_MODEL": "the model (sky_model)",
}


def _listed(names):
    """The images ``names`` in words: ``"restored image, residual and model"``."""
    return and_text([_IMAGES[name][0].lower() for name in names])


def _shown_images(images):
    """The names of the images of the columns of a figure of the Stokes planes."""
    names = (images.restored, "SKY_RESIDUAL", "SKY_MODEL")
    return [name for name in names if name in images.images]


def image_panel(name, plane, signed, limit=None, noise=None):
    """A panel with a plane of an image of :data:`_IMAGES`."""
    title, quantity, unit = _IMAGES[name]
    return {
        "plane": plane,
        "title": title,
        "quantity": quantity,
        "unit": unit,
        "stretch": "asinh",
        "signed": signed,
        "limit": limit,
        "noise": noise,
    }


def _first_plane_panels(images, channel):
    """The restored image and the residual of the first Stokes plane, or what the run
    kept of these images and the model; not the empty model of a run without
    deconvolution."""
    label = images.stokes[images.first_plane]
    names = _shown_images(images)
    if images.restored in names:
        names = names[:2]
    elif "SKY_RESIDUAL" in names and "SKY_MODEL" in names:
        if not np.any(images.planes("SKY_MODEL", channel, label)):
            names.remove("SKY_MODEL")
    panels = [
        image_panel(
            name,
            images.planes(name, channel, label),
            True
            if name == "SKY_RESIDUAL" or images.is_signed(channel, label)
            else None,
            noise=None
            if name == "SKY_MODEL"
            else _noise_or_none(images.noise_of_residual(channel, [label])),
        )
        for name in names
    ]
    for panel in panels:
        panel["title"] += f" ({plane_name(label)})"
    return panels


def draw_planes(planes_of, images, channel, title, subtitle, beam, region=None):
    """The figure with a row for each Stokes plane: the restored image, the residual and
    the model side by side.

    The restored images of Stokes Q, U and V have one scale of colors, and so have all
    residuals: a plane with nothing but noise looks faint beside the others.

    Parameters
    ----------
    planes_of : dict
        ``{name: planes (polarization, l, m)}`` of :data:`_IMAGES`.
    images : RunImages
    channel : int
        For the noise.
    title, subtitle : str
    beam : array_like, [3] or None
    region : dict, optional
        ``{"l": slice, "m": slice}``, a part of the image.

    Returns
    -------
    matplotlib.figure.Figure
    """
    from astroviper.distributed_applications.reports.report_plots import (
        plot_image_rows,
    )

    region = region or {}
    planes_of = {name: planes.isel(region) for name, planes in planes_of.items()}
    signed = [images.is_signed(channel, label) for label in images.stokes]
    noise = [images.noise_of_residual(channel, [label]) for label in images.stokes]
    first = images.first_plane

    def largest(planes, chosen):
        values = (np.nanmax(np.abs(planes.values[k]), initial=0.0) for k in chosen)
        return float(max(values, default=0.0)) or None

    # Those of the polarization, also where the total intensity of a Taylor term is signed.
    polarized = [
        k for k, label in enumerate(images.stokes) if images.is_signed(0, label)
    ]
    rows = []
    for index, label in enumerate(images.stokes):
        panels = []
        for name, planes in planes_of.items():
            panel = {"signed": signed[index] or None, "noise": None, "limit": None}
            if name == "SKY_RESIDUAL":
                panel.update(
                    signed=True,
                    noise=noise[first],
                    limit=largest(planes, range(len(noise))),
                )
            elif name != "SKY_MODEL":
                panel["noise"] = noise[index]
                if index in polarized:
                    panel["limit"] = largest(planes, polarized)
            panel["noise"] = _noise_or_none(
                np.nan if panel["noise"] is None else panel["noise"]
            )
            panels.append(image_panel(name, planes[index], **panel))
        rows.append(
            {
                "name": plane_name(label),
                "l": planes[index]["l"].values,
                "m": planes[index]["m"].values,
                "panels": panels,
            }
        )
    return plot_image_rows(
        rows,
        title,
        subtitle,
        _explanation(images, channel),
        beam,
        [_IMAGES[name][0] for name in planes_of],
    )


# --------------------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------------------


def add_summary(document, images, channel, sources, rows, name=None):
    """The first section of a report: one picture and a table in words.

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
        The name of the field for the title of the picture.
    """
    import pandas as pd

    from astroviper.distributed_applications.reports.report import guarded

    document.section("Summary")

    def picture(document):
        title = f"Field {name}: the image" if name else "The image"
        if images.n_channels > 1 and images.axis == "frequency":
            title += " in the channel with the most flux"
        document.figure(draw_sky(images, channel, title, sources), "summary")

    if _shown_images(images):
        guarded(document, "The picture of the summary", picture)
    table = [
        ("" if number else group, quantity, value)
        for group, entries in rows.items()
        for number, (quantity, value) in enumerate(
            entry for entry in entries if entry[1]
        )
    ]
    document.table(pd.DataFrame(table, columns=["", "quantity", "value"]).set_index(""))


def imaged_rows(images, run_input):
    """What was imaged, for the table of :func:`add_summary`.

    Parameters
    ----------
    images : RunImages
    run_input : RunInput or None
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
            ("Time", time_range_text(*run_input.time_range)),
            ("Visibilities", _spectral_windows_text(run_input)),
        ]
    cell_unit, cell_factor = angle_unit(images.cell_size, beam=True)
    size = np.array([len(images.l), len(images.m)])
    unit, factor = angle_unit(size.max() * images.cell_size)
    width, height = (number_text(n * images.cell_size * factor, 3) for n in size)
    centre = direction_text(images, [(0.0, 0.0)])[0]
    rows += [
        (
            "Planes of the image",
            f"{_channels_text(images)}; {_planes_text(images)}",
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
    """The row of the channels in which nothing was imaged, if there are any."""
    channels = images.channels_without_data
    if not channels:
        return []
    text = channels_text(channels, images.frequency)
    return [
        ("Channels without data", f"{len(channels)} of {images.n_channels}: {text}")
    ]


def _fields_text(fields):
    """The names of a few fields, or the number of many."""
    if len(fields) <= 3:
        return ", ".join(fields)
    return f"{len(fields)} fields, {fields[0]} to {fields[-1]}"


def time_range_text(first, last):
    """``"2017-09-29 21:33 to 2017-09-30 03:36 UTC, 6.04 hours"`` for times in seconds from
    1970 on."""
    from astropy.time import Time

    start, end = (
        Time(value, format="unix", scale="utc").strftime("%Y-%m-%d %H:%M")
        for value in (first, last)
    )
    if start == end:
        return f"{start} UTC"
    if start[:10] == end[:10]:
        end = end[11:]
    return f"{start} to {end} UTC, {duration_text(last - first)}"


def duration_text(seconds):
    """``"22.3 minutes"``, ``"6.04 hours"``, ``"12.5 days"`` or ``"5.31 years"``."""
    from astroviper.distributed_applications.reports.figure_style import number_text

    unit, length = next(
        (unit, length)
        for unit, length, fewest in _DURATIONS
        if seconds >= fewest * length
    )
    return f"{number_text(seconds / length, 3)} {unit}"


def _spectral_windows_text(run_input):
    """The channels of the visibilities in words."""
    from astroviper.distributed_applications.reports.figure_style import count_text

    windows = run_input.spectral_windows
    lowest = min(window[0] for window in windows)
    highest = max(window[1] for window in windows)
    n_channels = sum(window[2] for window in windows)
    widths = sorted({round(window[3], 3) for window in windows if window[3] > 0})
    text = f"{count_text(n_channels, 'channels')} at {lowest / 1e9:.6g}"
    text += f" to {highest / 1e9:.6g} GHz" if highest > lowest else " GHz"
    if len(widths) == 1:
        text += f", each {widths[0] / 1e6:.4g} MHz wide"
    if len(windows) > 1:
        text += f", in {len(windows)} spectral windows"
    return text


def _planes_text(images):
    """``"Stokes I, Q"`` or the correlations of the image."""
    name = "Stokes " if images.kind_of_plane == "Stokes plane" else ""
    return f"{name}{', '.join(images.stokes)}"


def _channels_text(images):
    """The channels of the image in words."""
    from astroviper.distributed_applications.reports.figure_style import count_text

    frequency = images.frequency / 1e9
    if images.axis != "frequency":
        terms = count_text(images.n_channels, "Taylor terms")
        text = f"{terms} about the reference frequency {frequency[0]:.6g} GHz"
        if images.data_frequency is not None:
            text += f", of {_frequency_range_text(images.data_frequency)}"
        return text
    if 1 < len(frequency) <= MAX_CHANNELS_WITH_IMAGES:
        *first, last = (f"{value:.6g}" for value in frequency)
        return f"{len(frequency)} channels at {', '.join(first)} and {last} GHz"
    return _frequency_range_text(images.frequency)


def _frequency_range_text(frequency):
    """``"8 channels from 1 to 2 GHz"`` for frequencies in Hz."""
    if len(frequency) == 1:
        return f"one channel at {frequency[0] / 1e9:.6g} GHz"
    first, last = frequency[0] / 1e9, frequency[-1] / 1e9
    return f"{len(frequency)} channels from {first:.6g} to {last:.6g} GHz"


def direction_text(images, places):
    """The directions of places ``(l, m)`` in words, ``""`` where the image has none."""
    from astropy.coordinates import SkyCoord

    from astroviper.processing_functions.coordinates.coordinate_transforms import (
        inverse_sin_project,
    )

    if images.centre is None:
        return [""] * len(places)
    centre, frame = images.centre
    right_ascension, declination = inverse_sin_project(centre, np.asarray(places)).T
    return [
        f"{text} ({frame})"
        for text in SkyCoord(
            right_ascension, declination, unit="rad", frame=frame
        ).to_string("hmsdms", precision=2)
    ]


def values_text(labels, values, unit="Jy/beam", digits=3):
    """``"I 22.2, Q 15.5, U 15.4 µJy per beam"``: a value for each Stokes plane, ``""``
    without a finite one."""
    from astroviper.distributed_applications.reports.figure_style import (
        brightness_unit,
        number_text,
    )

    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if not finite.size:
        return ""
    factor, name = brightness_unit(np.abs(finite).max(), unit)
    texts = (
        "not known" if not np.isfinite(value) else number_text(value * factor, digits)
        for value in values
    )
    texts = [f"{label} {text}" for label, text in zip(labels, texts, strict=True)]
    return f"{', '.join(texts)} {name}"


def statistic_of(statistics, image, name, channel):
    """A statistic of an image for each Stokes plane of a channel, NaN if the run did not
    record it."""
    found = (statistics or {}).get(image)
    if found is None or name not in found:
        return None
    values = found[name].isel(time=0).transpose(..., "polarization")
    return np.asarray(values.values[channel], dtype=np.float64)


def result_rows(images, channel, statistics, given_beam=False):
    """The numbers of the image in the channel with the most flux, for the table of
    :func:`add_summary`.

    Parameters
    ----------
    images : RunImages
    channel : int
    statistics : dict
        ``return_dict["image_statistics"]`` of the run.
    given_beam : bool, optional
        Whether the caller of the run gave the restoring beam.
    """
    from astroviper.distributed_applications.imaging.reports_generation.mosaic_report import (
        area_rows,
    )
    from astroviper.distributed_applications.reports.figure_style import (
        beam_text,
        power_text,
    )

    def of(image, name):
        return statistic_of(statistics, image, name, channel)

    rows = []
    if images.n_channels > 1:
        kind = f"{sentence(images.axis_name)} of these numbers"
        rows.append((kind, images.channel_text(channel)))
    beam = _beam_or_none(images, channel)
    if beam is not None:
        source = (
            "given to the run" if given_beam else "fit of the point spread function"
        )
        rows.append(("Restoring beam", f"{beam_text(beam)} ({source})"))
    noise = of("sky_residual", "mad_sigma")
    for quantity, name in (
        ("Noise of the residual", "mad_sigma"),
        ("Noise that the weights give", "sensitivity"),
        ("Largest residual", "peak"),
    ):
        values = of("sky_residual", name)
        if values is not None:
            values = np.abs(values)
            rows.append((quantity, values_text(images.stokes, values)))
    rows += area_rows(images, channel)
    peak = of(images.restored.lower(), "peak")
    if peak is not None:
        text = f"{'' if images.corrected else 'not '}corrected for the primary beam"
        rows.append(
            ("Peak of the image", f"{values_text(images.stokes, peak)}, {text}")
        )
    # The noise is that of an image that is not corrected for the primary beam.
    first = images.first_plane
    if images.restored in images.images and noise is not None and noise[first] > 0:
        peak = float(images.apparent(channel)[first].max())
        ratio = power_text(f"{peak / noise[first]:.3g}")
        text = f"the peak of {plane_name(images.stokes[first])}"
        if images.corrected:
            text += " before this correction"
        text += " divided by the noise of the residual"
        rows.append(("Dynamic range", f"{ratio}, {text}"))
    flux = _flux_of_model(images, channel)
    if flux is not None:
        text = values_text(images.stokes, flux, "Jy")
        text += ", corrected for the primary beam"
        elsewhere = [
            f"{100 * found.part:.2g} % of {label}"
            for label, found in images.model_in_sources(channel).items()
            if found.is_elsewhere
        ]
        if elsewhere:
            text += f"; in sources lie only {', '.join(elsewhere)}"
        rows.append(("Flux of the model", text))
    return rows


def _flux_of_model(images, channel):
    """The flux of the model on the sky in Jy for each Stokes plane: the model divided by
    the primary beam where this is not below the limit. ``None`` without these images."""
    if not {"SKY_MODEL", "PRIMARY_BEAM"} <= set(images.images):
        return None
    level = images.primary_beam(channel)
    model = images.planes("SKY_MODEL", channel)
    return [float((plane / level).sum(dtype=np.float64)) for plane in model]


# --------------------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------------------


def add_images(document, images, channel, sources, extremes=None):
    """The images of each Stokes plane: in each channel of an image with at most
    :data:`MAX_CHANNELS_WITH_IMAGES`, else in the channel with the most flux and the
    largest values over the channels; and the primary beam.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    images : RunImages
    channel : int
        The channel with the most flux, which the summary shows.
    sources : Sources or None
        Those of this channel.
    extremes : tuple of dict and str, optional
        ``{name: planes (polarization, l, m)}``: of each image the value that is farthest
        from 0 over the channels, with its sign; and a caption for the figure.
    """
    from astroviper.distributed_applications.reports.report import guarded

    document.section("Images")
    missing = [
        text for name, text in _KEPT_BY.items() if name not in _shown_images(images)
    ]
    if images.no_residual_text:
        missing.remove(_KEPT_BY["SKY_RESIDUAL"])
        document.note(images.no_residual_text)
    if images.restored not in images.images:
        missing.insert(0, "a restored image (that needs restore=True)")
    if missing:
        document.note(f"The run did not keep {and_text(missing)}.")
    channels = [channel]
    if images.n_channels <= MAX_CHANNELS_WITH_IMAGES:
        channels = list(range(images.n_channels))
    if not _shown_images(images):
        channels = []
    empty = [shown for shown in channels if shown in images.channels_without_data]
    if empty:
        document.note(
            "Without data, and therefore without a figure: "
            f"{channels_text(empty, images.frequency)}."
        )
    for shown in channels:
        if shown in empty:
            continue
        guarded(
            document,
            f"The figures of {images.axis_name} {shown}",
            _add_images_of_channel,
            images,
            shown,
            shown != channel,
        )
    if extremes:
        guarded(
            document,
            "The figure of the largest values over the channels",
            _add_extremes,
            images,
            channel,
            *extremes,
        )
    if images.phase_centers is not None:
        from astroviper.distributed_applications.imaging.reports_generation.mosaic_report import (
            add_phase_centers,
        )

        guarded(
            document,
            "The section on the phase centres",
            add_phase_centers,
            images,
            channel,
        )
    else:
        guarded(
            document,
            "The figure of the primary beam",
            _add_primary_beam,
            images,
            channel,
        )
    guarded(
        document, "The section on the sources", _add_sources, images, channel, sources
    )
    if images.spectral_index is not None:
        from astroviper.distributed_applications.imaging.reports_generation.taylor_term_report import (
            add_spectral_index,
        )

        guarded(
            document,
            "The section on the spectral index",
            add_spectral_index,
            images,
            sources,
        )


def _add_images_of_channel(document, images, channel, with_sky):
    """The figures of the Stokes planes of a channel, ``with_sky`` also that of the total
    intensity and the linear polarization. What the summary shows is not shown again."""
    ending = images.ending(channel)
    names = _shown_images(images)
    if len(images.stokes) == 1 and len(names) < 3 and not with_sky:
        document.text(
            f"{sentence(_listed(names))}{images.in_channel(channel)} are in the picture of "
            "the summary."
            if len(names) > 1
            else f"The {_listed(names)}{images.in_channel(channel)} is the picture of the "
            "summary."
        )
        return
    has_field = {"Q", "U"} <= set(images.stokes) and images.restored in images.images
    # A Taylor term but the first one has no polarization of its own.
    if has_field and not (with_sky and images.axis == "taylor_term"):
        if with_sky:
            document.figure(
                draw_sky(images, channel, "Total intensity and linear polarization"),
                f"polarization{ending}",
            )
        else:
            document.text(
                "The total intensity and the linear polarization"
                f"{images.in_channel(channel)} are in the picture of the summary."
            )
    planes_of = {name: images.planes(name, channel) for name in names}
    beam = _beam_or_none(images, channel)
    subtitle = subtitle_of(images, sentence(images.channel_text(channel)))
    n_planes = len(images.stokes)
    title = sentence(_listed(names))
    if n_planes > 1:
        title = f"The images of each {images.kind_of_plane}"
    if images.axis == "taylor_term" and images.n_channels > 1:
        title = f"{title} of Taylor term {channel}"
    document.figure(
        draw_planes(planes_of, images, channel, title, subtitle, beam),
        f"images{ending}",
    )
    region = emission_region(images, channel)
    if region is not None:
        document.figure(
            draw_planes(
                planes_of,
                images,
                channel,
                f"{title}: the region with the brightest emission",
                subtitle,
                beam,
                region,
            ),
            f"images_of_the_emission{ending}",
        )


def _add_extremes(document, images, channel, extremes, caption):
    """The figure of the values that are farthest from 0 over the channels."""
    document.figure(
        draw_planes(
            extremes,
            images,
            channel,
            "The largest value over the channels",
            subtitle_of(
                images,
                "The value of each pixel that is farthest from 0 in "
                f"{images.n_channels} channels, with its sign",
            ),
            _beam_or_none(images, channel),
        ),
        "largest_value_over_the_channels",
        caption=caption,
    )


def _add_primary_beam(document, images, channel):
    """The primary beam, one image if all Stokes planes have the same."""
    from astroviper.distributed_applications.reports.report_plots import (
        plot_sky_images,
    )

    if "PRIMARY_BEAM" not in images.images:
        document.note("The primary beam was not kept (primary_beam).")
        return
    planes = images.planes("PRIMARY_BEAM", channel)
    different = [0] + [
        index
        for index in range(1, len(images.stokes))
        if not np.array_equal(planes.values[index], planes.values[0], equal_nan=True)
    ]
    limit = images.primary_beam_limit
    # Half of the sensitivity in a corner only is not seen.
    has_half = np.mean(planes.values < 0.5) > 0.005
    has_limit = bool(np.any(planes.values < limit))
    panels = [
        {
            "plane": planes[index],
            "title": f"All {images.kind_of_plane}s"
            if len(different) == 1 and len(images.stokes) > 1
            else plane_name(images.stokes[index]),
            "quantity": "Primary beam",
            "unit": "",
            "signed": False,
            "limit": 1.0,
            "contours": [
                (planes[index], (level,), dash)
                for level, dash, is_there in (
                    (0.5, "-", has_half),
                    (limit, "--", has_limit),
                )
                if is_there
            ],
        }
        for index in different
    ]
    explanation = "Solid line: half of the sensitivity. " if has_half else ""
    explanation += (
        f"Dashed line: {limit:g}, the limit down to which the run images the sky."
        if has_limit
        else f"The primary beam is nowhere below {limit:g}, the limit down to which the "
        "run images the sky."
    )
    document.figure(
        plot_sky_images(
            panels,
            images.l,
            images.m,
            "The primary beam",
            images.primary_beam_text or sentence(images.channel_text(channel)),
            explanation,
        ),
        "primary_beam",
    )


# --------------------------------------------------------------------------------------
# Sources
# --------------------------------------------------------------------------------------


def _add_sources(document, images, channel, sources):
    """The brightest sources of a channel: a table of their places and brightness, one of
    their polarization, and their cut-outs."""
    document.subsection("The brightest sources")
    if sources is None:
        document.note(
            "No sources were sought: the run kept no restored image or model, or no beam."
        )
        return
    if not len(sources.places):
        document.note(
            f"No source is brighter than {SOURCE_TIMES_NOISE:g} times "
            f"{_name_of_noise(images)}"
            f"{images.in_channel(channel)}."
        )
        return
    _add_source_tables(document, images, channel, sources)
    _add_cut_outs(document, images, channel, sources)


def _name_of_noise(images):
    """What the search for sources took as the noise."""
    if images.noise is None:
        return "the robust rms of the image (the noise of the residual is not known)"
    return "the noise"


def _names_of_sources(images, sources):
    """The numbers and the places of the sources, in the unit of the axes of the image."""
    from astroviper.distributed_applications.reports.figure_style import (
        place_text,
        sky_frame,
    )

    frame = sky_frame(images.l, images.m)
    return [
        f"Source {number}, {place_text(images.l[place[0]], images.m[place[1]], frame)}"
        for number, place in enumerate(sources.places, start=1)
    ]


def _add_source_tables(document, images, channel, sources):
    """The tables of the sources. All values are those on the sky, corrected for the
    primary beam."""
    import pandas as pd

    from astroviper.distributed_applications.reports.figure_style import (
        brightness_unit,
        number_text,
        sky_frame,
    )
    from astroviper.processing_functions.image_analysis.bright_sources import (
        flux_of_sources,
    )

    pixels = tuple(sources.places.T)
    planes = images.planes(sources.image, channel)
    level = np.ones(len(sources.places))
    if "PRIMARY_BEAM" in images.images:
        level = images.primary_beam(channel).values[pixels].astype(np.float64)
    # The corrected image holds the brightness on the sky, the others that times the
    # primary beam.
    to_sky = np.ones_like(level) if images.corrected else 1.0 / level
    brightness = planes.values[(slice(None), *pixels)].T * to_sky[:, None]
    noise = np.stack(
        [
            images.noise_on_the_sky(channel, label, sources.places)
            for label in images.stokes
        ],
        axis=1,
    )
    width = images.beam_width(channel) / images.cell_size
    is_model = sources.image == "SKY_MODEL"
    first = images.first_plane
    sums, _ = flux_of_sources(planes.values[first], sources.regions, width)
    flux = sums * to_sky * (1.0 if is_model else images.beams_in_a_pixel(channel))

    l, m = images.l[pixels[0]], images.m[pixels[1]]  # noqa: E741
    frame = sky_frame(images.l, images.m)  # that of the figures
    scale, name = brightness_unit(np.nanmax(np.abs(brightness)))
    name = name.replace(" per ", "/")
    if is_model:
        name = name.replace("beam", "pixel")
    flux_scale, flux_name = brightness_unit(np.nanmax(np.abs(flux)), "Jy")
    index = pd.RangeIndex(1, len(l) + 1, name="source")
    label = images.stokes[first]
    places = pd.DataFrame(
        {
            "right ascension, declination": direction_text(
                images, np.stack([l, m], axis=1)
            ),
            f"east ({frame.unit})": [number_text(x * frame.factor, 4) for x in l],
            f"north ({frame.unit})": [number_text(x * frame.factor, 4) for x in m],
            "primary beam": [number_text(value, 3) for value in level],
            f"{label} ({name})": [
                with_noise(value * scale, error * scale)
                for value, error in zip(
                    brightness[:, first], noise[:, first], strict=True
                )
            ],
            f"flux {label} ({flux_name})": [
                number_text(value * flux_scale, 4) for value in flux
            ],
        },
        index=index,
    )
    if images.spectral_index is not None:
        places = places.assign(**images.spectral_index.columns(sources.places))
    if not any(places["right ascension, declination"]):
        places = places.drop(columns="right ascension, declination")
    found_in = "model" if is_model else "restored image"
    which = ""
    if not is_model:
        limit = f"above {SOURCE_TIMES_NOISE:g} times {_name_of_noise(images)}"
        is_full = len(sources.places) == MAX_SOURCES
        which = f": {f'the {MAX_SOURCES} brightest of ' if is_full else ''}all {limit}"
    document.table(
        places,
        caption=f"The brightest sources of the {found_in}{images.in_channel(channel)}"
        f"{which}. The place is that of the brightest pixel, the offsets are from the "
        "centre of the image. All values are divided by the primary beam. The flux is the "
        "sum over the region above 5 times the noise and one beam around it. Near a "
        "bright source a peak can also be an error of the calibration or of the "
        "deconvolution.",
    )
    others = [k for k in range(len(images.stokes)) if k != first]
    if is_model or not others:
        return
    columns = {
        f"{images.stokes[k]} ({name})": [
            with_noise(value * scale, error * scale)
            for value, error in zip(brightness[:, k], noise[:, k], strict=True)
        ]
        for k in others
    }
    caption = (
        "The polarization of the same sources at the same pixels, divided by the primary "
        "beam."
    )
    if {"Q", "U"} <= set(images.stokes):
        columns |= _polarization_columns(images, brightness, noise)
        caption += (
            " The linear polarization is given where it is above "
            f"{POLARIZED_TIMES_NOISE:g} times its noise; else 3 times the noise is its "
            "limit. The angle is that of the electric field from north through east."
        )
    document.table(pd.DataFrame(columns, index=index), caption=caption)


def with_noise(value, noise):
    """``"1.29 ± 0.07"``: a value with the digits that its noise allows."""
    from astroviper.distributed_applications.reports.figure_style import (
        number_text,
        power_text,
    )

    if not np.isfinite(value):
        return "not known"
    if not (np.isfinite(noise) and noise > 0):
        return number_text(value, 5)
    decimals = max(0, 1 - int(np.floor(np.log10(noise))))
    if decimals > 5:
        text = (
            number_text(value, 5) if abs(value) >= 1e-3 else power_text(f"{value:.2g}")
        )
        return f"{text} \N{PLUS-MINUS SIGN} {power_text(f'{noise:.2g}')}"
    text = f"{value + 0.0:.{decimals}f} \N{PLUS-MINUS SIGN} {noise:.{decimals}f}"
    return text.replace("-", "\N{MINUS SIGN}")


def _polarization_columns(images, brightness, noise):
    """The fraction and the angle of the linear polarization of sources, texts for the
    table."""
    from astroviper.distributed_applications.reports.figure_style import (
        number_text,
        power_text,
    )

    k_i, k_q, k_u = (
        images.stokes.index(label)
        for label in (images.stokes[images.first_plane], "Q", "U")
    )
    polarized = np.hypot(brightness[:, k_q], brightness[:, k_u])
    polarized_noise = np.sqrt(0.5 * (noise[:, k_q] ** 2 + noise[:, k_u] ** 2))
    known = np.isfinite(polarized_noise)
    clear = ~known | (polarized > POLARIZED_TIMES_NOISE * polarized_noise)
    angle = np.degrees(0.5 * np.arctan2(brightness[:, k_u], brightness[:, k_q]))
    fractions, angles = [], []
    for row, is_clear in enumerate(clear):
        total = brightness[row, k_i]
        if is_clear and polarized[row] > 0:
            fractions.append(f"{number_text(100.0 * polarized[row] / total, 3)} %")
            angles.append(
                f"{angle[row]:.1f}\N{DEGREE SIGN}".replace("-", "\N{MINUS SIGN}")
            )
        else:
            limit = 3.0 * np.nan_to_num(polarized_noise[row])
            fractions.append(f"< {power_text(f'{100.0 * limit / total:.2g}')} %")
            angles.append("")
    return {"linear polarization": fractions, "angle": angles}


def cut_outs(images, channel, sources):
    """The parts of the image around the sources of a channel.

    Parameters
    ----------
    images : RunImages
    channel : int
    sources : Sources

    Returns
    -------
    cut_outs : list of dict
        As :func:`~astroviper.distributed_applications.reports.report_plots.plot_sources`
        takes them, with an empty list of ``"panels"``.
    regions : list of dict
        Their pixels along ``l`` and ``m`` as slices.
    """
    from scipy.ndimage import find_objects

    width = images.beam_width(channel) / images.cell_size
    shape = (len(images.l), len(images.m))
    regions = []
    for place, box in zip(sources.places, find_objects(sources.regions), strict=True):
        reach = [
            max(place[axis] - box[axis].start, box[axis].stop - 1 - place[axis])
            for axis in range(2)
        ]
        half = max(_ZOOM_PIXELS, _ZOOM_BEAMS * width, max(reach) + 1.5 * width)
        half = int(np.ceil(min(half, _MAX_ZOOM_BEAMS * width)))
        regions.append(
            {
                name: slice(max(0, int(pixel) - half), min(n, int(pixel) + half + 1))
                for name, pixel, n in zip(("l", "m"), place, shape, strict=True)
            }
        )
    return [
        {
            "title": name,
            "l": images.l[region["l"]],
            "m": images.m[region["m"]],
            "centre": (images.l[place[0]], images.m[place[1]]),
            "panels": [],
        }
        for name, place, region in zip(
            _names_of_sources(images, sources), sources.places, regions, strict=True
        )
    ], regions


def _add_cut_outs(document, images, channel, sources):
    """Cut-outs around the sources: the restored image with the direction of the electric
    field, the residual and the model."""
    from astroviper.distributed_applications.reports.report_plots import plot_sources

    label = images.stokes[images.first_plane]
    has_field = {"Q", "U"} <= set(images.stokes) and images.restored in images.images
    shown, regions = cut_outs(images, channel, sources)
    # One image in memory at a time.
    for name in _shown_images(images):
        wanted = [label, "Q", "U"] if has_field and name == images.restored else [label]
        planes = images.planes(name, channel, wanted)
        noise = np.nan
        if name != "SKY_MODEL":
            noise = images.noise_of(channel, [label])
            field_noise = images.noise_of(channel, ["Q", "U"]) if has_field else np.nan
        for cut_out, region in zip(shown, regions, strict=True):
            part = planes.isel(region).copy()
            at_source = noise
            if np.ndim(noise):
                at_source = float(noise.isel(region).median())
            panel = image_panel(
                name,
                part[0],
                True if name == "SKY_RESIDUAL" else None,
                noise=_noise_or_none(at_source),
            )
            if len(wanted) == 3:
                level = field_noise
                if np.ndim(field_noise):
                    level = field_noise.isel(region).values
                known = np.any(np.isfinite(level))
                panel["electric_field"] = (part[1], part[2], level if known else None)
            cut_out["panels"].append(panel)
        planes = None
    for start in range(0, len(shown), SOURCES_PER_FIGURE):
        document.figure(
            plot_sources(
                shown[start : start + SOURCES_PER_FIGURE],
                "The brightest sources",
                subtitle_of(
                    images, f"{plane_name(label)}, {images.channel_text(channel)}"
                ),
                beam=_beam_or_none(images, channel),
            ),
            f"sources_from_{start + 1}",
        )


def add_spectra_of_sources(document, images, sources):
    """The spectra of the brightest sources, a figure.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    images : RunImages
        With a frequency axis.
    sources : Sources
    """
    import xarray as xr

    from astroviper.distributed_applications.reports.report_plots import (
        plot_spectra_of_sources,
    )

    pixels = {
        axis: xr.DataArray(values, dims="source")
        for axis, values in zip(("l", "m"), sources.places.T, strict=True)
    }
    spectra = images.images[sources.image].isel(pixels)
    spectra = spectra.transpose("source", "frequency", "polarization").values
    document.figure(
        plot_spectra_of_sources(
            images.frequency,
            spectra,
            _names_of_sources(images, sources),
            images.stokes,
            "Spectra of the brightest sources",
            *_IMAGES[sources.image][1:],
            subtitle=subtitle_of(images, "At the brightest pixel of each source"),
        ),
        "spectra_of_the_sources",
    )


# --------------------------------------------------------------------------------------
# Quality
# --------------------------------------------------------------------------------------


def add_residual_histograms(document, images, channel, statistics):
    """The pixels of the residual of each Stokes plane against Gaussian noise.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    images : RunImages
    channel : int
    statistics : dict
        ``return_dict["image_statistics"]`` of the run.
    """
    from astroviper.distributed_applications.reports.report_plots import (
        plot_residual_histograms,
    )

    document.subsection("Noise")
    if "SKY_RESIDUAL" not in images.images:
        document.note(
            images.no_residual_text or "The residual was not kept (sky_residual)."
        )
        return
    changes = ""
    if images.noise_model is not None:
        residual = [
            images.noise_model.flat_residual(channel, index)
            for index in range(len(images.stokes))
        ]
        if images.noise_model.channels.fits_each_pixel:
            changes = (
                " The pixels are divided by the noise that the primary beams give them, "
                "as a part of that in the centre."
            )
    else:
        residual = images.planes("SKY_RESIDUAL", channel)
        if "PRIMARY_BEAM" in images.images:
            residual = residual.where(images.primary_beam(channel) > 0)
        residual = residual.values
    calculated = statistic_of(statistics, "sky_residual", "sensitivity", channel)
    noise = [images.noise_of_residual(channel, [label]) for label in images.stokes]
    document.figure(
        plot_residual_histograms(
            [
                {
                    "title": plane_name(label),
                    "residual": residual[index],
                    "noise": noise[index],
                    "calculated": None if calculated is None else calculated[index],
                }
                for index, label in enumerate(images.stokes)
            ],
            "The pixels of the residual against noise",
            sentence(images.channel_text(channel)),
            "The noise of the image is the robust rms of the residual (from the median "
            "of the absolute deviations). A bin is a quarter of it wide. Pixels outside "
            "of the Gaussian are emission or errors that are left in the residual. Where "
            f"the histogram ends inside of it, the deconvolver put noise into the model.{changes}",
        ),
        "residual_against_noise",
    )
    if calculated is None or not np.isfinite(calculated).any():
        document.note(
            "The noise that the weights give was not recorded (a run records it for a "
            "report)."
        )
    else:
        ratio = np.asarray(noise) / calculated
        texts = ", ".join(
            f"{label} {value:.3g}"
            for label, value in zip(images.stokes, ratio, strict=True)
        )
        document.text(
            "Noise of the residual divided by the noise that the weights of the "
            f"visibilities give: {texts}. It is 1 for thermal noise and absolute weights, "
            "less if the model holds much noise, and more if errors are left in the "
            "residual."
        )


def add_uv_coverage(document, images, channel, run_input):
    """The coverage of the uv plane at the frequency of a channel, for Taylor terms at those
    of the channels that they come from."""
    from scipy.constants import speed_of_light

    from astroviper.distributed_applications.reports.report_plots import (
        plot_uv_coverage,
    )

    if run_input is None:
        return
    if images.axis == "frequency":
        frequency = images.frequency[[channel]]
        place = sentence(images.channel_text(channel))
    else:
        frequency = images.data_frequency
        place = f"All channels of the image: {_frequency_range_text(frequency)}"
        if len(frequency) > _MAX_UV_CHANNELS:
            drawn = np.linspace(0, len(frequency) - 1, _MAX_UV_CHANNELS)
            frequency = frequency[np.round(drawn).astype(int)]
            place += f"; {len(frequency)} of them are drawn"
    u, v = run_input.uvw.T[:2, None, :] * frequency[:, None] / speed_of_light
    document.figure(
        plot_uv_coverage(
            u,
            v,
            subtitle=f"{place}. The visibilities of the input, also the flagged ones",
        ),
        "uv_coverage",
    )


def add_point_spread_function(document, images, channel, given_beam=None):
    """The point spread function of a channel with the Gaussian fitted to it.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    images : RunImages
    channel : int
    given_beam : array_like, [3], optional
        The restoring beam that the caller of the run gave, in radians.
    """
    from astroviper.distributed_applications.reports.figure_style import number_text
    from astroviper.distributed_applications.reports.report_plots import (
        plot_point_spread_function,
    )

    document.subsection("Point spread function")
    if "POINT_SPREAD_FUNCTION" not in images.images:
        document.note("The point spread function was not kept (point_spread_function).")
        return
    beams = images.images.get(_FITTED_BEAMS)
    if beams is None:
        document.note(
            "The beam fit of the point spread function was not kept "
            "(beam_fit_params_point_spread_function)."
        )
        return
    index = {images.axis: channel, "polarization": images.first_plane}
    beam = beams.isel(index, missing_dims="ignore").values
    beam = np.asarray(beam, dtype=np.float64).ravel()
    if not np.isfinite(beam).all() or np.any(beam[:2] <= 0):
        document.note(
            "No Gaussian was fitted to the point spread function"
            f"{images.in_channel(channel)}."
        )
        return
    label = images.stokes[images.first_plane]
    document.figure(
        plot_point_spread_function(
            images.planes("POINT_SPREAD_FUNCTION", channel, label).values,
            images.l,
            images.m,
            beam,
            subtitle=f"{plane_name(label)}, {images.channel_text(channel)}",
            given_beam=given_beam,
        ),
        "point_spread_function",
    )
    across = beam[:2] / images.cell_size
    document.text(
        f"The fitted beam is {number_text(across[0], 3)} by {number_text(across[1], 3)} "
        f'pixels wide (cells of {images.cell_size * _ARCSEC:.4g}").'
    )
    if across[1] < 4.0:
        document.note(
            "Fewer than 4 pixels across the minor axis: the Gaussian is fitted to few "
            "pixels of the main lobe, and the fit changes with the cell."
        )


_FITTED_BEAMS = "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"
_RESTORING_BEAMS = "BEAM_FIT_PARAMS_SKY_RESTORED"


def add_beams(document, images, given_beam=None):
    """The beam of each channel, and the restoring beam.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    images : RunImages
    given_beam : array_like, [3], optional
        The restoring beam that the caller of the run gave, in radians.
    """
    document.subsection("Beams")
    fits = images.images.get(_FITTED_BEAMS)
    if fits is None:
        document.note(
            "The beam fits of the point spread function were not kept "
            "(beam_fit_params_point_spread_function), or no FITS file holds them."
        )
    else:
        if images.axis not in fits.dims:  # the same for all
            fits = fits.expand_dims(images.axis)
        fits = np.asarray(
            fits.transpose(images.axis, "polarization", "beam_params_label").values,
            dtype=np.float64,
        )
        _add_beam_table(document, images, fits)
    restoring = images.images.get(_RESTORING_BEAMS)
    if restoring is None:
        document.note(
            "No restoring beam was written: that needs restore=True, and for FITS files a "
            "restoring_beam."
        )
        return
    # A plane of a task that was skipped has no beam.
    planes = np.asarray(restoring.values, dtype=np.float64).reshape(-1, 3)
    planes = planes[np.isfinite(planes).all(axis=1) & (planes[:, :2] > 0).all(axis=1)]
    if not len(planes):
        document.note(
            "No plane was restored: no task wrote it, or no plane has a beam fit."
        )
    elif given_beam is None:
        each = "Each channel was" if images.axis == "frequency" else "All terms were"
        document.text(
            f"{each} restored with the Gaussian that was fitted to "
            f"{'its' if images.axis == 'frequency' else 'the'} point spread function "
            f"({plane_name(images.stokes[0])})."
        )
    else:
        _add_given_beam(document, images, fits, planes[0])


def _add_beam_table(document, images, fits):
    """The fits ``[n_channel, n_stokes, 3]`` of the point spread functions as a table:
    one row for each channel if all its Stokes planes have the same."""
    import pandas as pd

    columns = ['major axis (")', 'minor axis (")', "position angle (\N{DEGREE SIGN})"]
    factors = np.array([_ARCSEC, _ARCSEC, 180.0 / np.pi])
    # Without a fit the axes are NaN, or 0 in the channel of a run without data.
    fits = np.where((fits[..., :2] > 0).all(axis=-1, keepdims=True), fits, np.nan)
    same = np.array_equal(fits, np.broadcast_to(fits[:, :1], fits.shape), True)
    stokes = ["all"] if same else images.stokes
    values = (fits[:, : len(stokes)] * factors).reshape(-1, 3)
    is_long = len(values) > MAX_BEAM_ROWS
    # An ellipse is the same after half a turn: the angles from -90 to 90 degrees, for
    # their statistics at most 90 degrees from the first one.
    angle = values[:, 2]
    middle = angle[np.isfinite(angle)][0] if is_long and np.isfinite(angle).any() else 0
    values[:, 2] = middle + (angle - middle + 90.0) % 180.0 - 90.0
    index = pd.MultiIndex.from_product(
        [range(len(fits)), stokes], names=["channel", "Stokes"]
    )
    if images.axis != "frequency":
        index = index.droplevel("channel")
    frame = pd.DataFrame(values, columns=columns, index=index)
    caption = (
        "The beam: the Gaussian fitted to the point spread function "
        f"({_FITTED_BEAMS}). Its axes are full widths at half maximum, the position angle "
        "is from north through east."
    )
    if is_long:
        document.table(
            frame.groupby(level="Stokes").describe().T,
            caption=f"{caption} The statistics over {images.n_channels} channels.",
            float_format="{:.6g}",
        )
        return
    if images.axis == "frequency":
        frame.insert(
            0, "frequency (GHz)", np.repeat(images.frequency / 1e9, len(stokes))
        )
    document.table(frame, caption=caption, float_format="{:.6g}")


def _add_given_beam(document, images, fits, target):
    """A restoring beam that was given to the run, against the fits of the channels."""
    import pandas as pd

    from astroviper.distributed_applications.reports.figure_style import beam_text
    from astroviper.distributed_applications.reports.report_plots import (
        plot_restoring_beam_axes,
    )
    from astroviper.processing_functions.image_analysis.common_beam import (
        correcting_covariance,
        growth_factor,
    )

    text = (
        "Each plane was restored with the beam that was given to the run: "
        f"{beam_text(target)}."
    )
    if fits is None:
        document.text(text)
        return
    # The restore applies the beam of the first polarization to every plane.
    beams = fits[:, 0]
    _, _, state = correcting_covariance(beams, target)
    no_fit = state == "no fit"
    not_contained = state == "not contained"
    if not no_fit.all():
        major, minor = (
            span_text(*(f"{end:.4f}" for end in (ratios.min(), ratios.max())))
            for ratios in (target[:2] / beams[~no_fit, :2]).T
        )
        text += (
            f" Its axes are {major} times the major axes and {minor} times the minor axes "
            "of the fitted beams."
        )
    uncorrected = no_fit | not_contained
    if not uncorrected.any():
        text += " It contains the fitted beam of every channel."
    document.text(text)
    if images.axis == "frequency" and images.n_channels > MAX_CHANNELS_IN_TABLES:
        document.figure(
            plot_restoring_beam_axes(
                images.frequency,
                beams,
                target,
                not_contained,
                subtitle=f"Fits of {plane_name(images.stokes[0])}, whose beam is used for "
                "all planes",
            ),
            "beams_of_the_channels",
        )
    if not uncorrected.any():
        return
    growth = np.full(len(beams), np.nan)
    growth[not_contained] = growth_factor(beams[not_contained], target)
    document.table(
        pd.DataFrame(
            {
                "fitted beam": np.where(no_fit[uncorrected], "no fit", "not contained"),
                "growth factor": growth[uncorrected],
            },
            index=pd.Index(np.flatnonzero(uncorrected), name="channel"),
        ),
        caption="The channels whose residual was left as it is, neither convolved nor "
        "scaled: they have no fit, or the restoring beam does not contain their beam. It "
        "would contain it if it were larger by the growth factor.",
        float_format="{:.10g}",
    )


# The images of the statistics: {key: name}.
_IMAGES_OF_STATISTICS = {
    "sky_residual": "residual",
    "sky_model": "model",
    "sky_restored": "restored image",
    "sky_restored_primary_beam_corrected": "restored image corrected for the primary beam",
}
# The statistics of the table and of the figures. Those left out repeat them: the value
# farthest from 0 is the maximum or the minimum, the mean is the sum divided by the number
# of the pixels, and the standard deviation follows from the rms and the mean.
_STATISTICS = {
    "max": "largest",
    "min": "smallest",
    "rms": "rms",
    "mad_sigma": "robust rms",
    "median": "median",
    "sum": "flux",
}


def add_image_statistics(document, images, statistics):
    """The statistics of the images that the run recorded: for a few channels a table of
    the most telling ones, for more channels figures of them against frequency.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    images : RunImages
    statistics : dict
        ``return_dict["image_statistics"]`` of the run.
    """
    from astroviper.distributed_applications.reports.report_plots import (
        plot_image_statistics,
    )

    document.subsection("Statistics of the images")
    names = [name for name in _IMAGES_OF_STATISTICS if name in statistics]
    names += [name for name in statistics if name not in _IMAGES_OF_STATISTICS]
    if not names:
        document.note(
            "No statistics of the residual, the model or the restored images were "
            "recorded."
        )
    for name in names:
        of_image = statistics[name]
        area = _pixels_of_a_beam(images, name)
        described = _IMAGES_OF_STATISTICS.get(name, name)
        n_channels = images.n_channels
        flux = _flux_text(name, area)
        mask = of_image.attrs.get("mask_source")
        if n_channels <= MAX_CHANNELS_IN_TABLES:
            table = _statistics_table(images, of_image, area, name == "sky_model")
            words = [f"The {described} over all pixels."]
            if any(column.startswith("robust") for column in table):
                words.append(
                    "The robust rms is that of a Gaussian with the same median of the "
                    "absolute deviations."
                )
            words.append(flux)
            if "entropy" in table:
                words.append(
                    "The entropy is large for a residual that looks like noise."
                )
            document.table(table, caption=" ".join(words))
            _add_all_statistics(document, images, of_image, described, mask)
            continue
        figure = plot_image_statistics(
            {"image_statistics": statistics},
            image_variable=name,
            statistics=_statistics_of(name),
            unit="Jy/pixel" if name == "sky_model" else "Jy/beam",
            beam_area_pixels=area,
        )
        if figure is None:
            document.note(f"The statistics of the {described} are all NaN.")
            continue
        document.figure(
            figure,
            f"statistics_of_the_{name.removeprefix('sky_')}",
            caption=f"{flux} The mask of the statistics: {mask}.",
        )


def _flux_text(name, area):
    """How the flux of the statistics was made."""
    if name == "sky_model":
        return (
            "The flux is the sum of the pixels of the model, which is the sky times the "
            "primary beam."
        )
    if area is None:
        return "The flux is the sum of the pixels in Jy/beam: no beam was kept."
    beam = "fitted beam" if name == "sky_residual" else "restoring beam"
    return f"The flux is the sum of the pixels divided by the pixels of the {beam}."


def _pixels_of_a_beam(images, name):
    """The pixels in the beam of each channel of an image in Jy/beam (NaN without a
    beam), ``None`` if the beams were not kept."""
    beams = images.images.get(
        _FITTED_BEAMS if name == "sky_residual" else _RESTORING_BEAMS
    )
    if beams is None or name == "sky_model":
        return None
    beams = np.asarray(beams.isel(polarization=0).values, dtype=np.float64)
    beams = np.broadcast_to(beams.reshape(-1, 3), (images.n_channels, 3))
    cell_area = abs(float(images.l[1] - images.l[0]) * float(images.m[1] - images.m[0]))
    area = np.pi / (4.0 * np.log(2.0)) * beams[:, 0] * beams[:, 1] / cell_area
    return np.where(area > 0, area, np.nan)


def _statistics_of(name):
    """The names of the statistics of an image that are given. Most pixels of a model are
    empty: its median and its robust rms mean nothing."""
    of_noise = ("mad_sigma", "median") if name == "sky_model" else ()
    return [statistic for statistic in _STATISTICS if statistic not in of_noise]


def _statistics_table(images, statistics, area, is_model):
    """The statistics :data:`_STATISTICS`, a row for each plane."""
    import pandas as pd

    from astroviper.distributed_applications.reports.figure_style import (
        brightness_unit,
    )

    planes = statistics.isel(time=0).transpose(images.axis, "polarization")
    stokes = [str(label) for label in planes["polarization"].values]
    columns = {}
    for name in _statistics_of("sky_model" if is_model else ""):
        if name not in planes:
            continue
        values = np.asarray(planes[name].values, dtype=np.float64)
        unit = "Jy/pixel" if is_model else "Jy/beam"
        if name == "sum":
            unit = "Jy"
            if area is not None:
                values = values / np.asarray(area)[:, None]
            elif not is_model:
                unit = "Jy/beam"
        # The unit suits Taylor term 0: other terms can be larger by any factor.
        largest = values if images.axis == "frequency" else values[:1]
        factor, unit = brightness_unit(np.nanmax(np.abs(largest), initial=0.0), unit)
        unit = unit.replace(" per ", "/")
        columns[f"{_STATISTICS[name]} ({unit})"] = values.ravel() * factor
    if "entropy" in planes and np.isfinite(planes["entropy"]).any():
        columns["entropy"] = np.asarray(planes["entropy"].values).ravel()
    return pd.DataFrame(
        columns,
        index=pd.MultiIndex.from_product(
            [range(images.n_channels), stokes], names=[images.axis_name, "Stokes"]
        ),
    )


def _add_all_statistics(document, images, statistics, described, mask):
    """Every statistic that the run recorded of an image, for few readers."""
    import pandas as pd

    planes = statistics.isel(time=0).transpose(images.axis, "polarization")
    columns = [
        f"{channel}, {label}"
        for channel in range(images.n_channels)
        for label in planes["polarization"].values
    ]
    frame = pd.DataFrame(
        {
            str(name): np.asarray(planes[name].values, dtype=np.float64).ravel()
            for name in planes.data_vars
        },
        index=pd.Index(columns, name=f"{images.axis_name}, Stokes"),
    )
    document.details(
        f"All statistics of the {described}",
        f"In Jy/pixel or Jy/beam. Those with _masked: inside of the mask ({mask}).\n"
        + frame.T.to_string(float_format="{:.6g}".format),
    )
