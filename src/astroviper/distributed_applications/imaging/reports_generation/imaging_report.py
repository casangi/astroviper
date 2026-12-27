"""Sections of the reports that the imaging applications share: the images, their brightest
sources and their quality.

A section takes the images as
:class:`~astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages`
and does not know the application, which opens the images and puts the sections together.
"""

from __future__ import annotations

import contextlib

import numpy as np

from astroviper.distributed_applications.imaging.reports_generation.run_images import (
    CLEAR_TIMES_NOISE,
    MAX_SOURCES,
    SOURCE_TIMES_NOISE,
    TIMES_FLUX_OF_BEAM,
    and_text,
    channels_text,
    frequency_range_text,
    frequency_texts,
    plane_name,
    sentence,
    span_text,
)

# With at most so many channels each of them has its images.
MAX_CHANNELS_WITH_IMAGES = 4
# With at most so many channels the numbers of a channel are rows of a table; with more,
# a figure shows them against the frequency.
MAX_CHANNELS_IN_TABLES = 3
# At most this many rows of the table of the beams; of more, the figure is enough.
MAX_BEAM_ROWS = 64
# A region with the emission gets pictures of its own if it is smaller than this part of
# the image, at least so many beams wide, and holds what is above this part of the peak.
MAX_PART_OF_REGION = 0.25
LEVEL_OF_EMISSION = 0.01
# The polarization of a source is given where the linear polarization is above so many
# times its noise.
POLARIZED_TIMES_NOISE = 5.0
# The cut-out of a source: at least this many beams on either side of its middle, at least
# this many pixels, and at most so many beams.
_ZOOM_BEAMS = 3.0
_ZOOM_PIXELS = 8
_MAX_ZOOM_BEAMS = 40.0
# A restoring beam of fewer pixels than this is told on the first screen.
_FEW_PIXELS = 3.0
# A brightness between the pixels takes those at most so many pixels away.
_AROUND_A_PLACE = 10
# The coverage of the uv plane of Taylor terms is drawn at most at so many frequencies.
_MAX_UV_CHANNELS = 16
# The sources of one figure of cut-outs, and the panels of one figure of spectra.
SOURCES_PER_FIGURE = 4
_SPECTRA_PER_FIGURE = 10
# For each figure that shows the linear polarization.
TEXT_ON_THE_NOISE_OF_A_LENGTH = (
    "The noise makes the linear polarization, the length of a vector, larger than 0 at all "
    "pixels."
)

_ARCSEC = 180.0 / np.pi * 3600.0

# --------------------------------------------------------------------------------------
# Pictures of a channel
# --------------------------------------------------------------------------------------


def _noise_or_none(noise):
    """A noise for a scale of colors: ``None`` if it is not known."""
    return float(noise) if np.isfinite(noise) and noise > 0 else None


def emission_region(images, channel):
    """The part of a channel that holds the brightest emission, as ``{"l": slice, "m":
    slice}``, or ``None`` if it is not much smaller than the image. All Taylor terms have
    that of term 0.

    Parameters
    ----------
    images : RunImages
    channel : int
    """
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
    brightness = 0.0
    for label in images.stokes:
        plane = np.abs(images.apparent(channel, label).values)
        brightness = np.fmax(plane, brightness, out=plane)
    if "PRIMARY_BEAM" in images.images:
        level = images.primary_beam(channel).transpose("l", "m").values
        brightness[~(level > 0)] = 0.0
    peak = float(brightness.max())
    if not peak > 0:
        return None
    # Noise is no emission.
    noise = 0.0
    if not images.is_without_noise:
        noise = np.nan_to_num(images.noise_for_limits(channel, images.stokes))
    region = region_of_emission(
        brightness,
        images.beam_width(channel) / images.cell_size,
        level=min(max(LEVEL_OF_EMISSION, 5.0 * noise / peak), 0.5),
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


def _brightest_source(images, sources):
    """The name and the region of the brightest extended source, or without one of the
    brightest source, with the emission around it; ``None`` if it is not much smaller than
    the image."""
    if sources is None or not len(sources.places):
        return None

    def is_small(region):
        n_pixels = np.prod([axis.stop - axis.start for axis in region.values()])
        return n_pixels < MAX_PART_OF_REGION * len(images.l) * len(images.m)

    number = int(np.argmax(sources.is_extended))  # 0 without an extended one
    if sources.image != "SKY_MODEL":
        region, found = _emission_around(images, sources, number)
        if is_small(region):
            texts = [str(one + 1) for one in found]
            if len(texts) == 1:
                return _name_of_a_source(sources, number), region
            if len(texts) > 2 and found[-1] - found[0] == len(found) - 1:
                return f"Sources {texts[0]} to {texts[-1]}", region
            return f"Sources {and_text(texts)}", region
    region = cut_outs(images, sources.channel, sources)[1][number]
    return (_name_of_a_source(sources, number), region) if is_small(region) else None


def _name_of_a_source(sources, number):
    """``"Source 6, extended"`` for the index 5."""
    return f"Source {number + 1}{', extended' if sources.is_extended[number] else ''}"


def _emission_around(images, sources, number):
    """The region of the emission that hangs together with a source above 0.1 % of its peak
    and 5 times the noise: a radio galaxy has several maxima, each a source of its own.

    Returns
    -------
    region : dict
        ``{"l": slice, "m": slice}``.
    numbers : numpy.ndarray of int
        The indices of the sources in this emission, sorted.
    """
    from scipy.ndimage import label as label_regions

    from astroviper.processing_functions.image_analysis.known_sky_comparison import (
        region_of_emission,
    )

    label = images.stokes[images.first_plane]
    plane = images.apparent(sources.channel, label).values
    place = tuple(sources.places[number])
    level = max(1e-3 * abs(plane[place]), 5.0 * sources.noise)
    parts, _ = label_regions(np.abs(plane) > level)
    of_sources = parts[tuple(sources.places.T)]
    region = region_of_emission(
        parts == parts[place],
        images.beam_width(sources.channel) / images.cell_size,
        smallest_beams=2 * _ZOOM_BEAMS,
    )
    numbers = np.flatnonzero(of_sources == parts[place])
    return dict(zip(("l", "m"), region, strict=True)), numbers


def draw_sky(images, channel, title, sources=None):
    """The picture of a channel: the total intensity and the linear polarization with the
    direction of the electric field, or, without Stokes Q and U, the restored image and
    the residual. It shows the whole image, and below it the region with the brightest
    emission if this is small; if emission lies all over the image, its brightest extended
    source, or else its brightest source.

    Parameters
    ----------
    images : RunImages
    channel : int
    title : str
    sources : Sources, optional
        For circles with numbers in the whole image, and for the source below it.

    Returns
    -------
    matplotlib.figure.Figure
    """
    from astroviper.distributed_applications.reports.report_plots import (
        plot_image_rows,
    )

    region = emission_region(images, channel)
    part = _brightest_source(images, sources)
    if region is not None:
        part = "The brightest emission", region
    marks, explanation = _circles_of(images, sources)
    has_field = {"Q", "U"} <= set(images.stokes) and images.restored in images.images
    if has_field and not images.is_without_noise:
        explanation = " ".join(
            filter(None, [explanation, TEXT_ON_THE_NOISE_OF_A_LENGTH])
        )
    names = [] if has_field else shown_images(images)[:2]
    panels = (_field_panels if has_field else _first_plane_panels)(images, channel)
    rows = [
        {
            "l": images.l,
            "m": images.m,
            "panels": [{**panels[0], "marks": marks}, *panels[1:]],
        }
    ]
    if part is not None:
        name, region = part
        rows[0]["name"] = "The whole image"
        rows.append(
            {
                "name": name,
                "l": images.l[region["l"]],
                "m": images.m[region["m"]],
                "panels": [_part_of_panel(panel, region) for panel in panels],
            }
        )
    return plot_image_rows(
        rows,
        title,
        subtitle_of(images, sentence(images.channel_text(channel)), names),
        explanation,
        _beam_or_none(images, channel),
        blank=images.text_on_blank_pixels,
        whole_frame=images.frame,
    )


def subtitle_of(images, text, names=()):
    """``text``, with a sentence on the restored image if there is one, and on the residual
    and the model if a figure with the images ``names`` shows them beside an image that is
    corrected for the primary beam.

    Parameters
    ----------
    images : RunImages
    text : str
    names : sequence of str, optional
        Of the variables.
    """
    if not images.restored_name:
        return text
    text = f"{text}. {images.restored_name}."
    others = [name for name in names if name in _KEPT_BY]
    if not images.corrected or not others:
        return text
    are = "are not: they are" if len(others) > 1 else "is not: it is"
    return f"{text} The {_listed(others)} {are} the sky times the primary beam."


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
    """A panel with the pixels of a region only."""
    part = {**panel, "plane": panel["plane"].isel(region)}
    if panel.get("relative_noise") is not None:
        part["relative_noise"] = panel["relative_noise"].isel(region)
    if panel.get("electric_field") is not None:
        # The noise is a number, or an image if it is not the same at all places.
        part["electric_field"] = tuple(
            plane.isel(region) if np.ndim(plane) else plane
            for plane in panel["electric_field"]
        )
    return part


def _field_panels(images, channel):
    """The panels of the total intensity and of the linear polarization of a channel."""
    label = images.stokes[images.first_plane]
    first, stokes_q, stokes_u = (
        images.planes(images.restored, channel, plane) for plane in (label, "Q", "U")
    )
    of_both = {
        "stretch": "asinh",
        "electric_field": images.field_and_depth(channel, (stokes_q, stokes_u)),
        "relative_noise": images.relative_noise(channel),
    }
    return [
        {
            "plane": first,
            "title": "Total intensity (Stokes I)",
            **images.noise_of_colors(channel, [label]),
            **of_both,
            **images.rings(channel),
        },
        {
            "plane": np.hypot(stokes_q, stokes_u),
            "title": "Linear polarization",
            "length_name": "the linear polarization",
            **images.noise_of_colors(channel, ["Q", "U"]),
            **of_both,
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


def shown_images(images):
    """The names of the images of the columns of a figure of the Stokes planes.

    Parameters
    ----------
    images : RunImages
    """
    names = (images.restored, "SKY_RESIDUAL", "SKY_MODEL")
    return [name for name in names if name in images.images]


def noise_and_beam(images, name, channel, stokes):
    """What the image ``name`` of :data:`_IMAGES` has for itself, for :func:`image_panel`:
    ``"noise"`` in Jy/beam, which the scale of colors begins with, ``None`` if it is not
    known, and for a model; ``"has_noise"``, whether it is a noise
    (:meth:`RunImages.noise_of_colors`); and the ``"beam"`` of a residual that the
    restoration took to another one.

    Parameters
    ----------
    images : RunImages
    name : str
        Of the variable.
    channel : int
    stokes : list of str
    """
    if name == "SKY_MODEL":
        return {}
    if name != "SKY_RESIDUAL":
        return images.noise_of_colors(channel, stokes)
    beam = None
    if images.restored_noise is not None:
        beam = images.restored_noise.beam_of_residual(channel)
    return {
        "noise": _noise_or_none(images.noise_of_residual(channel, stokes)),
        "has_noise": not images.is_without_noise,
        "beam": beam,
    }


def image_panel(name, plane, signed, limit=None, noise=None, beam=None, **more):
    """A panel with a plane of an image of :data:`_IMAGES`, and with the entries ``more``
    of a panel.

    Parameters
    ----------
    name : str
        Of the variable.
    plane : xarray.DataArray
        ``(l, m)``.
    signed : bool
        Whether the image holds values of both signs.
    limit, noise : float, optional
        The end of the scale of colors, and the noise in the unit of the image.
    beam : array_like, [3], optional
        In radians, if it is not that of the figure.
    **more
        Other entries of a panel
        (:func:`~astroviper.distributed_applications.reports.report_plots.plot_sky_images`).
    """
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
        "beam": beam,
        "beam_name": f"in the {title.lower()} the fitted beam",
        # A model is not convolved.
        "has_beam": name != "SKY_MODEL",
        **more,
    }


def _first_plane_panels(images, channel):
    """The restored image and the residual of the first Stokes plane, or what the run
    kept of these images and the model; not the empty model of a run without
    deconvolution."""
    label = images.stokes[images.first_plane]
    names = shown_images(images)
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
            **noise_and_beam(images, name, channel, [label]),
            relative_noise=images.relative_noise(channel)
            if name == images.restored
            else None,
        )
        for name in names
    ]
    for panel in panels:
        panel["title"] += f" ({plane_name(label)})"
    panels[0] |= images.rings(channel)
    return panels


def _image_with_rings(names):
    """The image of some that has rings at the point sources that the model lists beside its
    pixels: the model, or the first one if it is not among them."""
    return "SKY_MODEL" if "SKY_MODEL" in names else next(iter(names))


def draw_planes(
    planes_of,
    images,
    channel,
    title,
    subtitle,
    beam,
    region=None,
    beam_channel=None,
    n_channels=1,
):
    """The figure with a row for each Stokes plane: the restored image, the residual and
    the model side by side.

    The restored images of Stokes Q, U and V have one scale of colors, and so have their
    models and all residuals: a plane with nothing but noise looks faint beside the
    others. The point sources that the model lists beside its pixels have rings in its
    image, or in the first one if there is none of the model.

    Parameters
    ----------
    planes_of : dict
        ``{name: planes (polarization, l, m)}`` of :data:`_IMAGES`.
    images : RunImages
    channel : int
        For the noise and the beam of the residual.
    title, subtitle : str
    beam : array_like, [3] or None
    region : dict, optional
        ``{"l": slice, "m": slice}``, a part of the image.
    beam_channel : int, optional
        The channel whose primary beam tells where the restored image has much noise, by
        default ``channel``.
    n_channels : int, optional
        The planes hold the values farthest from 0 of so many channels.

    Returns
    -------
    matplotlib.figure.Figure
    """
    from astroviper.distributed_applications.reports.report_plots import (
        end_of_scale,
        plot_image_rows,
    )

    region = region or {}
    planes_of = {name: planes.isel(region) for name, planes in planes_of.items()}
    signed = [images.is_signed(channel, label) for label in images.stokes]
    first = images.first_plane
    relative_noise = images.relative_noise(
        channel if beam_channel is None else beam_channel
    )
    if relative_noise is not None:
        relative_noise = relative_noise.isel(region)
    # Only the restored image is divided by the primary beam.
    noise_of = {name: None for name in planes_of} | {images.restored: relative_noise}

    def largest(name, chosen):
        planes = planes_of[name].values
        ends = [end_of_scale(planes[index], noise_of[name]) for index in chosen]
        return max(ends, default=0.0) or None

    # Those of the polarization, also where the total intensity of a Taylor term is signed.
    polarized = [
        k for k, label in enumerate(images.stokes) if images.is_signed(0, label)
    ]
    with_rings = _image_with_rings(planes_of)
    rows = []
    for index, label in enumerate(images.stokes):
        panels = []
        for name, planes in planes_of.items():
            rings = {}
            if name == with_rings and n_channels == 1:
                rings = images.rings(channel, label)
            is_residual = name == "SKY_RESIDUAL"
            limit = None
            if is_residual:
                limit = largest(name, range(len(images.stokes)))
            elif index in polarized:
                limit = largest(name, polarized)
            # All residuals have one scale.
            of_scale = images.stokes[first] if is_residual else label
            panels.append(
                image_panel(
                    name,
                    planes[index],
                    is_residual or signed[index] or None,
                    limit,
                    **noise_and_beam(images, name, channel, [of_scale]),
                    relative_noise=noise_of[name],
                    n_planes=n_channels,
                    beam_width=images.beam_width(channel)
                    if images.beams is not None
                    else np.nan,
                    **rings,
                )
            )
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
        images.text_on_blank_pixels,
    )


def direction_text(images, places, decimals=2):
    """The directions of places ``(l, m)`` in words, ``""`` where the image has none.

    Parameters
    ----------
    images : RunImages
    places : array_like, [n, 2]
        In radians.
    decimals : int, optional
        Of the seconds.
    """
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
        ).to_string("hmsdms", precision=decimals)
    ]


def statistic_of(statistics, image, name, channel):
    """A statistic of an image for each Stokes plane of a channel, ``None`` if the run did
    not record it.

    Parameters
    ----------
    statistics : dict or None
        As ``return_dict["image_statistics"]``.
    image, name : str
        The key of the image, and the name of the statistic.
    channel : int
    """
    found = (statistics or {}).get(image)
    if found is None or name not in found:
        return None
    values = found[name].isel(time=0).transpose(..., "polarization")
    return np.asarray(values.values[channel], dtype=np.float64)


# --------------------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------------------


def add_images(document, images, channel, sources):
    """The images of each Stokes plane: in each channel of an image with at most
    :data:`MAX_CHANNELS_WITH_IMAGES`, else in the channel with the most flux and, of each
    pixel, the value that is farthest from 0 over the channels; and the primary beam.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    images : RunImages
    channel : int
        The channel with the most flux, which the summary shows.
    sources : Sources or None
        Those of this channel.
    """
    from astroviper.distributed_applications.reports.report import guarded

    document.section("Images")
    missing = [
        text for name, text in _KEPT_BY.items() if name not in shown_images(images)
    ]
    if images.no_residual_text:
        missing.remove(_KEPT_BY["SKY_RESIDUAL"])
        document.note(images.no_residual_text)
    if images.restored not in images.images:
        missing.insert(0, "a restored image (that needs restore=True)")
    if missing:
        document.note(f"The run did not keep {and_text(missing)}.")
    channels = [channel]
    has_all = images.n_channels <= MAX_CHANNELS_WITH_IMAGES
    if has_all:
        channels = list(range(images.n_channels))
    if not shown_images(images):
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
    if channels and not has_all and images.axis == "frequency":
        guarded(
            document,
            "The figure of the largest values over the channels",
            _add_largest_over_the_channels,
            images,
            channel,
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
    if images.max_listed_sources:
        from astroviper.distributed_applications.imaging.reports_generation.point_source_report import (
            add_listed_sources,
        )

        guarded(
            document,
            "The section on the listed point sources",
            add_listed_sources,
            images,
            channel,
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
    names = shown_images(images)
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
    subtitle = subtitle_of(images, sentence(images.channel_text(channel)), names)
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


def _add_largest_over_the_channels(document, images, channel):
    """The figure of the values that are farthest from 0 over the channels."""
    from astroviper.distributed_applications.reports.figure_style import count_text

    names = shown_images(images)
    # The primary beam is narrowest at the highest frequency.
    frequency = images.without_empty_channels(images.frequency)
    n_with_data = np.count_nonzero(np.isfinite(frequency))
    channels = count_text(n_with_data, "channels")
    if n_with_data < images.n_channels:
        channels = f"the {channels} with data"
    document.figure(
        draw_planes(
            {name: images.farthest_from_zero(name) for name in names},
            images,
            channel,
            "The largest value over the channels",
            subtitle_of(
                images,
                f"The value of each pixel that is farthest from 0 in {channels}, with its "
                "sign",
                names,
            ),
            _beam_or_none(images, channel) if images.beams_are_the_same else None,
            beam_channel=int(np.nanargmax(frequency)),
            n_channels=n_with_data,
        ),
        "largest_value_over_the_channels",
    )


def _add_primary_beam(document, images, channel):
    """The primary beam, one image if all Stokes planes have the same."""
    from astroviper.distributed_applications.reports.report_plots import (
        plot_sky_images,
    )

    if "PRIMARY_BEAM" not in images.images:
        document.note("The primary beam was not kept (primary_beam).")
        return
    different = {}
    for label in images.stokes:
        plane = images.planes("PRIMARY_BEAM", channel, label)
        if not any(
            np.array_equal(plane, other, equal_nan=True) for other in different.values()
        ):
            different[label] = plane
    limit = images.primary_beam_limit
    # Half of the sensitivity in a corner only is not seen.
    has_half = any(np.mean(plane.values < 0.5) > 0.005 for plane in different.values())
    has_limit = any(np.any(plane.values < limit) for plane in different.values())
    panels = [
        {
            "plane": plane,
            "title": f"All {images.kind_of_plane}s"
            if len(different) == 1 and len(images.stokes) > 1
            else plane_name(label),
            "quantity": "Primary beam",
            "unit": "",
            "signed": False,
            "limit": 1.0,
            "contours": [
                (plane, (level,), dash)
                for level, dash, is_there in (
                    (0.5, "-", has_half),
                    (limit, "--", has_limit),
                )
                if is_there
            ],
        }
        for label, plane in different.items()
    ]
    explanation = "Solid line: half of the sensitivity. " if has_half else ""
    explanation += (
        f"Dashed line: {limit:g}, the limit down to which images are corrected for the "
        "primary beam."
        if has_limit
        else f"The primary beam is nowhere below {limit:g}, the limit down to which images "
        "are corrected for it."
    )
    document.figure(
        plot_sky_images(
            panels,
            images.l,
            images.m,
            "The primary beam",
            images.primary_beam_text or sentence(images.channel_text(channel)),
            explanation,
            tallest=2.4,  # a smooth image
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
            f"{_name_of_noise(images, channel)}"
            f"{images.in_channel(channel)}."
        )
        return
    _add_source_tables(document, images, channel, sources)
    _add_cut_outs(document, images, channel, sources)


def _name_of_noise(images, channel):
    """What the search for sources took as the noise."""
    if images.noise is None:
        return "the robust rms of the image (the noise of the residual is not known)"
    if images.why_noise_is_unknown(channel):
        return "the robust rms of the image (its noise is not known)"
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
        columns_in_one_unit,
        number_text,
        sky_frame,
    )
    from astroviper.processing_functions.image_analysis.bright_sources import (
        flux_of_sources,
        pixels_of_sources,
    )

    pixels = tuple(sources.places.T)
    level = np.ones(len(sources.places))
    if "PRIMARY_BEAM" in images.images:
        level = images.primary_beam(channel).values[pixels].astype(np.float64)
    # The corrected image holds the brightness on the sky, the others that times the
    # primary beam.
    to_sky = np.ones_like(level) if images.corrected else 1.0 / level
    brightness = np.stack(
        [
            images.planes(sources.image, channel, label).values[pixels] * to_sky
            for label in images.stokes
        ],
        axis=1,
    )
    is_model = sources.image == "SKY_MODEL"
    noise = np.full(brightness.shape, np.nan)
    if not is_model:
        for index, label in enumerate(images.stokes):
            noise[:, index] = images.noise_on_the_sky(channel, label, sources.places)
    width = images.beam_width(channel) / images.cell_size
    first = images.first_plane
    on_sky = images.planes(sources.image, channel, images.stokes[first]).values
    if not images.corrected and "PRIMARY_BEAM" in images.images:
        # Pixel by pixel: the primary beam is not the same over a large source.
        on_sky = on_sky / images.primary_beam(channel).values
    sums, n_pixels = flux_of_sources(on_sky, sources.regions, width)
    flux = sums * (1.0 if is_model else images.beams_in_a_pixel(channel))
    of_flux = np.full(len(flux), np.nan)
    if not is_model:
        of_flux = images.noise_of_sum(channel, images.stokes[first], n_pixels) / level
    fluxes, unit_of_flux = texts_with_noise(flux, of_flux, "Jy")

    l, m = images.l[pixels[0]], images.m[pixels[1]]  # noqa: E741
    frame = sky_frame(images.l, images.m)  # that of the figures
    # One unit for all Stokes planes and their noise.
    ((name, scaled),) = columns_in_one_unit(
        {"": np.stack([brightness, noise])}, "Jy/pixel" if is_model else "Jy/beam"
    ).items()
    by_plane = {
        label + name: [
            with_noise(value, error) for value, error in scaled[:, :, k].T.tolist()
        ]
        for k, label in enumerate(images.stokes)
    }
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
            label + name: by_plane.pop(label + name),
            f"flux {label} ({unit_of_flux})": fluxes,
        },
        index=index,
    )
    has_residual = "SKY_RESIDUAL" in images.images and images.noise is not None
    if has_residual:
        residual = np.abs(images.residual_in_noise(channel, label))
        places["largest residual / noise"] = [
            number_text(np.nanmax(residual[box][near]))
            for box, near in pixels_of_sources(sources.regions, width)
        ]
    if sources.is_extended.any():
        places["shape"] = np.where(sources.is_extended, "extended", "")
    if images.spectral_index is not None:
        from astroviper.distributed_applications.imaging.reports_generation.taylor_term_report import (
            index_columns,
        )

        places = places.assign(**index_columns(images.spectral_index, sources.places))
    if not any(places["right ascension, declination"]):
        places = places.drop(columns="right ascension, declination")
    has_beam = "PRIMARY_BEAM" in images.images
    if not has_beam:
        places = places.drop(columns="primary beam")
    found_in = "model" if is_model else "restored image"
    which = ""
    if not is_model:
        limit = f"above {SOURCE_TIMES_NOISE:g} times "
        limit += _name_of_noise(images, channel)
        which = f": all {limit}"
        if len(sources.places) >= MAX_SOURCES:
            which = (
                f" {limit}: the {MAX_SOURCES} with the highest peaks before the correction "
                "for the primary beam, and those of the three with the most flux that are "
                "not among them"
            )
    on_the_sky = "All values are divided by the primary beam."
    if not (has_beam or images.corrected):
        on_the_sky = (
            "The values are not divided by the primary beam, which the run did not keep "
            "(primary_beam)."
        )
    elif images.spectral_index is not None and not images.spectral_index.is_of_sky:
        on_the_sky = (
            "All values but the spectral index are divided by the primary beam."
        )
    extended = (
        " A source is called extended if its flux is more than "
        f"{TIMES_FLUX_OF_BEAM:g} times that of a source like the beam with the same peak."
        if sources.is_extended.any()
        else ""
    )
    left = (
        f" The largest residual of Stokes {label} in this region, without its sign, tells how "
        "deep the source was cleaned."
        if has_residual
        else ""
    )
    edge = "1 % of the peak" if is_model else "5 times the noise"
    on_errors = "" if is_model else images.text_on_the_errors(channel)
    document.table(
        places,
        caption=f"The brightest sources of the {found_in}{images.in_channel(channel)}"
        f"{which}. The place is that of the brightest pixel, the offsets are from the "
        f"centre of the image. {on_the_sky} The flux is the sum "
        f"{'of the model ' if is_model else ''}over the region above {edge} and one beam "
        f"around it.{extended}{left} Near a bright source a peak can also be an error of the "
        "calibration "
        f"or of the deconvolution. {on_errors}".rstrip(),
    )
    if is_model or not by_plane:
        return
    columns = by_plane
    divided = ", divided by the primary beam" if has_beam or images.corrected else ""
    caption = f"The polarization of the same sources at the same pixels{divided}."
    if {"Q", "U"} <= set(images.stokes):
        polarization, n_limits = _polarization_columns(images, brightness, noise)
        columns |= polarization
        if "angle" in polarization:
            caption += (
                " The angle of the linear polarization is that of the electric field from "
                "north through east."
            )
        if n_limits:
            caption += (
                f" < : not detected at {POLARIZED_TIMES_NOISE:g} times the noise; the limit "
                "is the measured value plus 3 times the noise."
            )
    document.table(pd.DataFrame(columns, index=index), caption=caption)


def with_noise(value, noise):
    """``"1.29 ± 0.17"``: a value with the digits that its noise allows, or with four if this
    is not known.

    Parameters
    ----------
    value, noise : float
    """
    from astroviper.distributed_applications.reports.figure_style import number_text

    if not np.isfinite(value):
        return "not known"
    if not (np.isfinite(noise) and noise > 0):
        return number_text(value)
    decimals = max(0, 1 - int(np.floor(np.log10(noise))))
    comma = "," if abs(value) >= 1e4 else ""
    # The sum has no sign for a value that is rounded to 0.
    text = f"{round(float(value), decimals) + 0.0:{comma}.{decimals}f}"
    text += f" \N{PLUS-MINUS SIGN} {noise:.{decimals}f}"
    return text.replace("-", "\N{MINUS SIGN}")


def texts_with_noise(values, noise, unit="Jy/beam"):
    """Values with their noise (:func:`with_noise`) in one unit, in which the smallest noise
    needs at most three decimals.

    Parameters
    ----------
    values, noise : array_like, [n]
        In ``unit``; NaN where one is not known.
    unit : {"Jy/beam", "Jy", "Jy/pixel"}, optional

    Returns
    -------
    texts : list of str
    name : str
        The unit, as ``"mJy per beam"``.
    """
    from astroviper.distributed_applications.reports.figure_style import brightness_unit

    values, noise = (np.asarray(x, dtype=np.float64) for x in (values, noise))
    factor, name = brightness_unit(np.nanmax(np.abs(values), initial=0.0), unit)
    is_known = np.isfinite(values) & (noise > 0)
    smallest = noise.min(where=is_known, initial=np.inf)
    if is_known.any() and smallest * factor < 0.01:
        factor, name = brightness_unit(100.0 * smallest, unit)
    texts = [
        with_noise(*pair) for pair in zip(values * factor, noise * factor, strict=True)
    ]
    return texts, name


def _polarization_columns(images, brightness, noise):
    """The linear polarization of sources, and its angle if one of them is polarized, with
    their errors, as texts for the columns of a table; and the number of the sources with a
    limit only. The polarization is a part of the total intensity, or in the unit of the
    image if this has no Stokes I."""
    from astroviper.distributed_applications.reports.figure_style import (
        columns_in_one_unit,
        power_text,
    )

    k_q, k_u = (images.stokes.index(label) for label in "QU")
    polarized = np.hypot(brightness[:, k_q], brightness[:, k_u])
    polarized_noise = np.sqrt(0.5 * (noise[:, k_q] ** 2 + noise[:, k_u] ** 2))
    known = np.isfinite(polarized_noise)
    clear = ~known | (polarized > POLARIZED_TIMES_NOISE * polarized_noise)
    limit = polarized + 3.0 * np.nan_to_num(polarized_noise)
    name, unit = "linear polarization", ""
    numbers = np.stack([polarized, polarized_noise, limit])
    if "I" in images.stokes:
        unit = " %"
        numbers *= 100.0 / brightness[:, images.stokes.index("I")]
    else:
        ((name, numbers),) = columns_in_one_unit({name: numbers}).items()
    angle = np.degrees(0.5 * np.arctan2(brightness[:, k_u], brightness[:, k_q]))
    values, angles = [], []
    for row, is_clear in enumerate(clear):
        if is_clear and polarized[row] > 0:
            values.append(f"{with_noise(*numbers[:2, row])}{unit}")
            # The noise across the vector (Q, U) turns it by twice the angle.
            error = np.degrees(0.5 * polarized_noise[row] / polarized[row])
            angles.append(f"{with_noise(angle[row], error)}\N{DEGREE SIGN}")
        else:
            values.append(f"< {power_text(f'{numbers[2, row]:.2g}')}{unit}")
            angles.append("")
    n_limits = angles.count("")
    columns = {name: values}
    if n_limits < len(angles):
        columns["angle"] = angles
    return columns, n_limits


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
    for name in shown_images(images):
        wanted = [label, "Q", "U"] if has_field and name == images.restored else [label]
        planes = [images.planes(name, channel, plane) for plane in wanted]
        own = noise_and_beam(images, name, channel, [label])
        if name == _image_with_rings(shown_images(images)):
            own |= images.rings(channel, label)
        if name == images.restored:
            noise = images.noise_of(channel, [label])
        for cut_out, region in zip(shown, regions, strict=True):
            part = [plane.isel(region).copy() for plane in planes]
            if name == images.restored and np.ndim(noise):
                own["noise"] = _noise_or_none(float(noise.isel(region).median()))
            panel = image_panel(
                name, part[0], True if name == "SKY_RESIDUAL" else None, **own
            )
            if len(wanted) == 3:
                panel["electric_field"] = images.field_and_depth(
                    channel, part[1:], region
                )
            cut_out["panels"].append(panel)
        planes = None
    for start in range(0, len(shown), SOURCES_PER_FIGURE):
        document.figure(
            plot_sources(
                shown[start : start + SOURCES_PER_FIGURE],
                "The brightest sources",
                subtitle_of(
                    images,
                    f"{plane_name(label)}, {images.channel_text(channel)}",
                    shown_images(images),
                ),
                beam=_beam_or_none(images, channel),
                blank=images.text_on_blank_pixels,
            ),
            f"sources_from_{start + 1}",
        )


def _fluxes_of_sources(images, sources, is_sum):
    """The flux of the sources on the sky in each channel and its noise, both ``[n_source,
    n_channels, n_stokes]`` in Jy.

    A source with ``is_sum`` has the sum over the
    :func:`~astroviper.processing_functions.image_analysis.bright_sources.pixels_of_sources`
    for the widest beam of all channels. The others, which are not wider than the beam, have
    the flux of a point source at one place for all channels, that of their maximum between
    the pixels in the channel in which they were found: at a pixel beside it a beam that gets
    smaller with the frequency would make a spectrum steeper. The flux is NaN in a channel
    that has no value there, because the primary beam is below the limit."""
    from astroviper.processing_functions.image_analysis.bright_sources import (
        pixels_of_sources,
        place_of_maximum,
    )
    from astroviper.processing_functions.image_analysis.known_sky_comparison import (
        values_at_places,
    )

    n_channels, stokes = images.n_channels, images.stokes
    is_model = sources.image == "SKY_MODEL"
    widths = np.sqrt(np.prod(images.beams_of_channels[:, :2], axis=1))
    pixels = pixels_of_sources(
        sources.regions, float(np.nanmax(widths)) / images.cell_size
    )
    level = None
    if "PRIMARY_BEAM" in images.images:
        level = images.images["PRIMARY_BEAM"].isel(polarization=0)
        level = level.transpose("frequency", "l", "m")
        has_value = images.primary_beam(sources.channel).values > 0
        pixels = [(box, near & has_value[box]) for box, near in pixels]
    flux = np.empty((len(pixels), n_channels, len(stokes)))
    noise = np.empty_like(flux)
    at_source = np.ones((len(pixels), n_channels, 1))
    image = images.images[sources.image].transpose(
        "frequency", "polarization", "l", "m"
    )

    def on_the_sky(channels):
        """The planes of some channels corrected for the primary beam, and this beam."""
        planes, beam = image[channels].values, None
        if level is not None:
            beam = level[channels].values
            beam = np.where(beam >= images.primary_beam_limit, beam, np.nan)
            if is_model or not images.corrected:
                planes = planes / beam[:, None]
        return planes, beam

    places = sources.places.astype(np.float64)
    if not np.all(is_sum):
        (plane,), _ = on_the_sky([sources.channel])
        plane = np.abs(plane[images.first_plane])
        found = np.array([place_of_maximum(plane, place) for place in sources.places])
        places = np.where(np.isfinite(found), found, places)
    first = np.array([images.l[0], images.m[0]])
    places = first + places * ([images.l[1], images.m[1]] - first)
    for block in images.blocks_of_channels(sources.image):
        planes, beam = on_the_sky(block)
        if beam is not None:
            at_source[:, block, 0] = beam[(slice(None), *sources.places.T)].T
        for number, (box, near) in enumerate(pixels):
            if is_sum[number]:
                flux[number, block] = planes[(..., *box)].sum(
                    axis=(-2, -1), where=near, dtype=np.float64
                )
                continue
            rows, columns = (
                slice(max(0, pixel - _AROUND_A_PLACE), pixel + _AROUND_A_PLACE + 1)
                for pixel in sources.places[number]
            )
            flux[number, block] = values_at_places(
                planes[..., rows, columns],
                places[[number]],
                images.l[rows],
                images.m[columns],
                images.beams_of_channels[block, None],
            )[..., 0]
    n_pixels = np.array([np.count_nonzero(near) for _, near in pixels])
    for channel in range(n_channels):
        if not is_model:
            flux[is_sum, channel] *= images.beams_in_a_pixel(channel)
        for index, label in enumerate(stokes):
            noise[:, channel, index] = images.noise_of_sum(channel, label, n_pixels)
            if not is_sum.all():
                of_beam = images.noise_of_restored(channel, [label])
                noise[~is_sum, channel, index] = of_beam
    return flux, np.where(np.isfinite(flux), noise / at_source, np.nan)


def add_spectra_of_sources(document, images, sources):
    """The spectra of the brightest sources: their flux on the sky in each channel, a table
    for at most :data:`MAX_CHANNELS_IN_TABLES` channels and figures for more.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    images : RunImages
        With a frequency axis.
    sources : Sources
    """
    from astroviper.distributed_applications.reports.report_plots import (
        plot_spectra_of_sources,
    )

    # The noise of a brightness at a restoring beam that the run got would have to be
    # measured in each channel; that of a sum is known. A model has no beam.
    has_own_noise = any(map(images.has_own_noise, range(images.n_channels)))
    is_sum = sources.is_extended | has_own_noise | (sources.image == "SKY_MODEL")
    flux, noise = _fluxes_of_sources(images, sources, is_sum)
    region = "the sum over its region"
    text = f"The flux of each source on the sky, {region}"
    if not is_sum.all():
        text = (
            "The flux of each source on the sky: the brightness at one place for all "
            f"channels, its maximum in channel {sources.channel}"
        )
        if is_sum.any():
            text += f"; of an extended source {region}"
    # Why a flux is not known
    missing = [images.text_on_empty_channels] if images.channels_without_data else []
    of_data = np.delete(flux, images.channels_without_data, axis=1)
    if "PRIMARY_BEAM" in images.images and np.isnan(of_data).any():
        missing.append(
            "A source that reaches beyond the place where the primary beam is "
            f"{images.primary_beam_limit:g} has no flux in this channel."
        )
    flux = images.without_empty_channels(flux, axis=1)
    noise = images.without_empty_channels(noise, axis=1)
    if images.n_channels <= MAX_CHANNELS_IN_TABLES:
        caption = " ".join([f"{text}.", *missing])
        if np.isfinite(noise).any():
            caption += (
                " Stokes planes in which a source has no flux above "
                f"{CLEAR_TIMES_NOISE:g} times its noise in any channel are left out."
            )
        document.table(_table_of_spectra(images, flux, noise), caption=caption)
        return
    names = [
        f"{name}{', extended' if is_extended else ''}"
        for name, is_extended in zip(
            _names_of_sources(images, sources), sources.is_extended, strict=True
        )
    ]
    n_shown = _SPECTRA_PER_FIGURE // min(2, len(images.stokes))
    for start in range(0, len(names), n_shown):
        shown = slice(start, start + n_shown)
        document.figure(
            plot_spectra_of_sources(
                images.frequency,
                flux[shown],
                names[shown],
                images.stokes,
                "Spectra of the brightest sources",
                "Flux",
                "Jy",
                subtitle=text,
                explanation=" ".join(missing),
                noise=noise[shown],
            ),
            f"spectra_of_the_sources{f'_from_{start + 1}' if start else ''}",
        )


def _table_of_spectra(images, flux, noise):
    """The fluxes ``[n_source, n_channels, n_stokes]`` in Jy with their ``noise``, a row for
    each source and Stokes plane with flux and a column for each channel."""
    import pandas as pd

    has_flux = np.abs(np.nan_to_num(flux)) > CLEAR_TIMES_NOISE * np.nan_to_num(noise)
    has_flux = has_flux.any(axis=1)
    has_flux[:, images.first_plane] = True
    texts, unit = texts_with_noise(flux.ravel(), noise.ravel(), "Jy")
    texts = np.reshape(texts, flux.shape)
    channels = [
        f"channel {channel}, {frequency} GHz ({unit})"
        for channel, frequency in enumerate(
            frequency_texts(images.frequency, images.frequency)
        )
    ]
    rows = {
        (source + 1, images.stokes[plane]): texts[source, :, plane]
        for source, plane in np.argwhere(has_flux)
    }
    frame = pd.DataFrame.from_dict(rows, orient="index", columns=channels)
    frame.index = pd.MultiIndex.from_tuples(rows, names=["source", "Stokes"])
    return frame


# --------------------------------------------------------------------------------------
# Quality
# --------------------------------------------------------------------------------------


def add_residual_histograms(document, images, channel, statistics):
    """The pixels of the residual of each Stokes plane against Gaussian noise, for data
    without noise against a Gaussian with their rms.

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

    document.subsection("Residual" if images.is_without_noise else "Noise")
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
    title, noise_name = "The pixels of the residual against noise", "noise"
    of_pixels = f", {images.pixels_of_noise}" * bool(images.pixels_of_noise)
    explanation = (
        "The noise of the residual is its robust rms (from the median of the absolute "
        f"deviations{of_pixels}). A bin is a quarter of it wide. Pixels outside of the "
        "Gaussian are "
        "emission or errors that are left in the residual. Where the histogram ends inside "
        "of it, the deconvolver put noise into the model."
    )
    if images.is_without_noise:
        # The noise that the weights give is not in these data.
        calculated = None
        title, noise_name = "The pixels of the residual", "rms"
        explanation = (
            f"{images.text_without_noise} The Gaussian has the robust rms of the residual "
            "(from the median of the absolute deviations). A bin is a quarter of it wide. "
            "Pixels outside of the Gaussian are emission or errors that the deconvolution "
            "left at a few places."
        )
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
            title,
            sentence(images.channel_text(channel)),
            f"{explanation}{changes}",
            noise_name=noise_name,
        ),
        "residual_against_noise",
    )
    if images.is_without_noise:
        return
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
    of the channels that they come from.

    Parameters
    ----------
    document : Report
    images : RunImages
    channel : int
    run_input : RunInput or None
    """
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
        frequency = images.frequency_with_data
        place = f"All channels of the image: {frequency_range_text(frequency)}"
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
    from astroviper.distributed_applications.reports.report_plots import (
        plot_point_spread_function,
    )

    document.subsection("Point spread function")
    if "POINT_SPREAD_FUNCTION" not in images.images:
        document.note("The point spread function was not kept (point_spread_function).")
        return
    beams = _fits_of_beams(images, given_beam)
    if beams is None:
        document.note(
            "The beam fit of the point spread function was not kept "
            "(beam_fit_params_point_spread_function)."
        )
        return
    beam = beams[channel, images.first_plane]
    if not np.isfinite(beam).all():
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
    text = (
        f"The fitted beam is {_width_in_pixels(images, beam)} pixels wide (cells of "
        f"{images.cell_size * _ARCSEC:.4g} arcsec)."
    )
    smallest = _smallest_beam(beams[:, images.first_plane])
    if _width_in_pixels(
        images, beams[smallest, images.first_plane]
    ) != _width_in_pixels(images, beam):
        beam = beams[smallest, images.first_plane]
        text += (
            f" The smallest one of all channels is {_width_in_pixels(images, beam)} pixels "
            f"wide, in {images.channel_text(smallest)}."
        )
    document.text(text)
    # The number in the text is rounded.
    if beam[1] / images.cell_size < 3.95:
        document.note(
            "Fewer than 4 pixels across the minor axis: the Gaussian is fitted to few "
            "pixels of the main lobe, and the fit changes with the cell."
        )


def _smallest_beam(beams):
    """The number of the smallest one of some beams ``[n, 3]``, at least one of them
    known."""
    return int(np.nanargmin(np.prod(beams[:, :2], axis=1)))


def _width_in_pixels(images, beam):
    """The axes of a beam in pixels, in words."""
    from astroviper.distributed_applications.reports.figure_style import number_text

    major, minor = beam[:2] / images.cell_size
    return f"{number_text(major, 3)} by {number_text(minor, 3)}"


def few_pixels_problem(images):
    """A sentence on a restoring beam of fewer than :data:`_FEW_PIXELS` pixels, for the first
    screen of a report: how much of the brightness of a point source its brightest pixel can
    miss. ``""`` for wider beams.

    Parameters
    ----------
    images : RunImages
    """
    beams = images.beams_of_channels
    if images.restored not in images.images or not np.isfinite(beams).any():
        return ""
    channel = _smallest_beam(beams)
    major, minor, angle = beams[channel] / [images.cell_size, images.cell_size, 1.0]
    if np.sqrt(major * minor) >= _FEW_PIXELS:
        return ""
    # A source at each place between four pixels, and the pixels about it. For a round beam
    # the farthest place is the middle.
    places = np.stack(np.meshgrid(*2 * [np.linspace(0.0, 1.0, 21)]), axis=-1)
    pixels = np.stack(np.meshgrid(*2 * [np.arange(-1, 3)]), axis=-1).reshape(-1, 2)
    distance = places[:, :, None] - pixels
    along = distance @ [np.sin(angle), -np.cos(angle)]
    across = distance @ [np.cos(angle), np.sin(angle)]
    nearest = ((along / major) ** 2 + (across / minor) ** 2).min(axis=-1)
    lost = 1.0 - 0.5 ** (4.0 * nearest.max())
    return (
        f"The restoring beam is only {_width_in_pixels(images, beams[channel])} pixels wide"
        f"{images.in_channel(channel)}: the brightest pixel of a point source between the "
        f"pixels can be up to {100.0 * lost:.2g} % too faint. Smaller cells avoid it."
    )


_FITTED_BEAMS = "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"
_RESTORING_BEAMS = "BEAM_FIT_PARAMS_SKY_RESTORED"


def _fits_of_beams(images, given_beam):
    """The Gaussians fitted to the point spread functions ``[n_channels, n_stokes, 3]`` as
    :meth:`~astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages.beam`,
    NaN without a fit; ``None`` if the run did not keep them. Without a given beam the
    restoring beams are these fits, too."""
    fits = images.images.get(_FITTED_BEAMS)
    if fits is None and given_beam is None:
        fits = images.images.get(_RESTORING_BEAMS)
    if fits is None:
        return None
    if images.axis not in fits.dims:  # the same for all
        fits = fits.expand_dims({images.axis: images.n_channels})
    fits = fits.transpose(images.axis, "polarization", "beam_params_label").values
    fits = np.asarray(fits, dtype=np.float64)
    # Without a fit the axes are NaN or 0, but the restoring beam of a channel without data
    # is that of another channel.
    fits = np.where((fits[..., :2] > 0).all(axis=-1, keepdims=True), fits, np.nan)
    return images.without_empty_channels(fits)


def _add_figure_of_beams(
    document, images, fits, restoring_beam=None, not_contained=None
):
    """The figure of the fitted beams ``[n_channels, 3]`` of all channels, NaN without a
    fit, and of a ``restoring_beam`` that was given to the run."""
    from astroviper.distributed_applications.reports.report_plots import (
        plot_restoring_beam_axes,
    )

    text = f"Fits of {plane_name(images.stokes[0])}, whose beam is used for all planes."
    document.figure(
        plot_restoring_beam_axes(
            images.frequency,
            fits,
            restoring_beam,
            not_contained,
            subtitle=f"{text} {images.text_on_empty_channels}".rstrip(),
        ),
        "beams_of_the_channels",
    )


def add_beams(document, images, given_beam=None):
    """The beam of each channel, a table for a few channels and a figure for more, and the
    restoring beam.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    images : RunImages
    given_beam : array_like, [3], optional
        The restoring beam that the caller of the run gave, in radians.
    """
    from astroviper.distributed_applications.reports.figure_style import beam_text

    document.subsection("Beams")
    fits = _fits_of_beams(images, given_beam)
    is_cube = images.axis == "frequency" and images.n_channels > MAX_CHANNELS_IN_TABLES
    if fits is None:
        document.note(
            "The beam fits of the point spread function were not kept "
            "(beam_fit_params_point_spread_function), or no FITS file holds them."
        )
    else:
        has_fit = np.isfinite(fits[:, 0]).all(axis=1)
        if is_cube and given_beam is None and has_fit.any():
            if images.beams_are_the_same:
                document.text(
                    "The beam of all channels is the same but for less than about 1 %: "
                    f"{beam_text(np.median(fits[has_fit, 0], axis=0))}."
                )
            else:
                _add_figure_of_beams(document, images, fits[:, 0])
        _add_beam_table(document, images, fits, is_cube)
    restoring = images.images.get(_RESTORING_BEAMS)
    if restoring is None:
        document.note(
            "No restoring beam was written: that needs restore=True. FITS files hold it in "
            "the restored image that is not corrected for the primary beam, or that of a "
            "run with a restoring_beam."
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


def _add_beam_table(document, images, fits, is_fold):
    """The fits ``[n_channels, n_stokes, 3]`` of the point spread functions as a table: one
    row for each channel if all its Stokes planes have the same."""
    import pandas as pd

    if images.axis != "frequency":
        fits = fits[:1]  # All Taylor terms have the same.
    if len(fits) * fits.shape[1] > MAX_BEAM_ROWS:
        return
    columns = [
        "major axis (arcsec)",
        "minor axis (arcsec)",
        "position angle (\N{DEGREE SIGN})",
    ]
    factors = np.array([_ARCSEC, _ARCSEC, 180.0 / np.pi])
    same = np.array_equal(fits, np.broadcast_to(fits[:, :1], fits.shape), True)
    stokes = ["all"] if same else images.stokes
    values = (fits[:, : len(stokes)] * factors).reshape(-1, 3)
    # An ellipse is the same after half a turn.
    values[:, 2] = (values[:, 2] + 90.0) % 180.0 - 90.0
    index = pd.MultiIndex.from_product(
        [range(len(fits)), stokes], names=["channel", "Stokes"]
    )
    if images.axis != "frequency":
        index = index.droplevel("channel")
    frame = pd.DataFrame(values, columns=columns, index=index)
    if images.axis == "frequency":
        frequency = frequency_texts(images.frequency, images.frequency)
        frame.insert(0, "frequency (GHz)", np.repeat(frequency, len(stokes)))
    fold = contextlib.nullcontext()
    if is_fold:
        fold = document.fold("The beam of each channel")
    with fold:
        document.table(
            frame,
            caption="The Gaussian fitted to the point spread function. Its axes are full "
            "widths at half maximum, the position angle is from north through east.",
        )


def _add_given_beam(document, images, fits, target):
    """A restoring beam that was given to the run, against the fits of the channels."""
    import pandas as pd

    from astroviper.distributed_applications.reports.figure_style import beam_text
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
    beams = np.nan_to_num(fits[:, 0])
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
    uncorrected[images.channels_without_data] = False
    if not uncorrected.any():
        with_data = " with data" if images.channels_without_data else ""
        text += f" It contains the fitted beam of every channel{with_data}."
    document.text(text)
    if images.axis == "frequency" and images.n_channels > MAX_CHANNELS_IN_TABLES:
        _add_figure_of_beams(document, images, fits[:, 0], target, not_contained)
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
# farthest from 0 is the maximum or the minimum, and the standard deviation follows from
# the rms and the mean.
_STATISTICS = {
    "max": "largest",
    "min": "smallest",
    "rms": "rms",
    "mad_sigma": "robust rms",
    "median": "median",
}
# Those of a model, most of whose pixels are empty: its flux and no median. The sum over an
# image with noise in all pixels is no flux: that of its sources is given.
_STATISTICS_OF_THE_MODEL = {
    "max": "largest",
    "min": "smallest",
    "rms": "rms",
    "sum": "flux",
}


_TEXT_ON_THE_FITTED_RESIDUAL = (
    "The residual of the fitted Taylor terms over all pixels, as the restored image holds "
    "it. The residual in the image store is that before this fit, the weighted sums of the "
    "channels."
)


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
    import xarray as xr

    from astroviper.distributed_applications.reports.figure_style import pixels_text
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
    # A gap in every curve, and no number in the tables.
    has_data = np.ones(images.n_channels, dtype=bool)
    has_data[images.channels_without_data] = False
    statistics = {
        name: statistics[name].where(xr.DataArray(has_data, dims=images.axis))
        for name in names
    }
    for name in names:
        of_image = statistics[name]
        described = _IMAGES_OF_STATISTICS.get(name, name)
        is_model = name == "sky_model"
        flux = ""
        if is_model:
            flux = (
                "The flux is the sum of the pixels of the model, which is the sky times "
                "the primary beam."
            )
            if images.max_listed_sources:
                flux += " The point sources that it lists beside them are not in it."
        mask = _mask_in_words(of_image)
        unit = "Jy/pixel" if is_model else "Jy/beam"
        # The noise and the largest residual are what most readers want.
        fold = contextlib.nullcontext()
        if name != "sky_residual":
            fold = document.fold(f"The statistics of the {described}")
        if images.n_channels <= MAX_CHANNELS_IN_TABLES:
            table = _statistics_table(images, of_image, is_model)
            pixels = pixels_text(of_image.attrs.get("pixels_source"))
            words = [f"The {described} over {pixels}."]
            is_fitted = images.axis == "taylor_term" and name == "sky_residual"
            if is_fitted:
                words = [_TEXT_ON_THE_FITTED_RESIDUAL]
            if any(column.startswith("robust") for column in table):
                words.append(
                    "The robust rms is that of a Gaussian with the same median of the "
                    "absolute deviations."
                )
                model = images.noise_model if is_fitted else None
                if model is not None and model.channels.fits_each_pixel:
                    words.append(
                        "It is taken after a division of the residual by the noise that "
                        "the primary beams give each pixel, as a part of that in the "
                        "centre."
                    )
            with fold:
                document.table(table, caption=" ".join([*words, flux]).rstrip())
                with document.fold(f"All statistics of the {described}"):
                    _add_all_statistics(document, images, of_image, unit, mask)
            continue
        figure = plot_image_statistics(
            {"image_statistics": statistics},
            image_variable=name,
            statistics=list(_STATISTICS_OF_THE_MODEL if is_model else _STATISTICS),
            subtitle=images.text_on_empty_channels,
            unit=unit,
        )
        if figure is None:
            document.note(f"The statistics of the {described} are all NaN.")
            continue
        with fold:
            document.figure(
                figure,
                f"statistics_of_the_{name.removeprefix('sky_')}",
                caption=f"{flux} {mask}".lstrip(),
            )


def _mask_in_words(statistics):
    """Which pixels the statistics take as those inside of the mask, a sentence."""
    from astroviper.distributed_applications.reports.figure_style import pixels_text

    source = statistics.attrs.get("mask_source")
    if source is None:
        return "The run had no mask."
    where = "the area in which the deconvolver sought the emission"
    if source.startswith("PRIMARY_BEAM"):  # PRIMARY_BEAM >= 0.2
        where = pixels_text(source)
    return f"Inside of the mask: {where}."


def _statistics_table(images, statistics, is_model):
    """The statistics :data:`_STATISTICS` of an image, or those of a model, a row for each
    plane."""
    import pandas as pd

    from astroviper.distributed_applications.reports.figure_style import (
        columns_in_one_unit,
    )

    planes = statistics.isel(time=0).transpose(images.axis, "polarization")
    stokes = [str(label) for label in planes["polarization"].values]
    of_image = _STATISTICS_OF_THE_MODEL if is_model else _STATISTICS
    columns = {
        words: np.asarray(planes[name].values, dtype=np.float64).ravel()
        for name, words in of_image.items()
        if name in planes
    }
    flux = {name: columns.pop(name) for name in ("flux",) if name in columns}
    unit = "Jy/pixel" if is_model else "Jy/beam"
    return pd.DataFrame(
        columns_in_one_unit(columns, unit) | columns_in_one_unit(flux, "Jy"),
        index=pd.MultiIndex.from_product(
            [range(images.n_channels), stokes], names=[images.axis_name, "Stokes"]
        ),
    )


def _add_all_statistics(document, images, statistics, unit, mask):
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
        index=pd.Index(columns),
    )
    document.table(
        frame.T.rename_axis(f"{images.axis_name}, Stokes"),
        caption=f"In {unit}. Those with _masked: only of the pixels inside of the mask. "
        f"{mask}",
        float_format="{:.6g}",
    )
