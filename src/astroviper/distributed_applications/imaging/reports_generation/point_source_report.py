"""The section of a report on the point sources that the sky model lists beside its pixels
(:mod:`~astroviper.processing_functions.visibility_prediction.point_source_list`)."""

from __future__ import annotations

import numpy as np

from astroviper.distributed_applications.imaging.reports_generation.imaging_report import (
    POLARIZED_TIMES_NOISE,
    direction_text,
    texts_with_noise,
    with_noise,
)
from astroviper.distributed_applications.imaging.reports_generation.run_images import (
    span_text,
)

# At most this many of the listed point sources in the tables, the brightest ones.
MAX_LISTED_SOURCES = 20
# The place of a source is known to about the width of the beam over twice its signal to
# noise: the last digit of its direction is at most this part of the width.
_PART_OF_THE_BEAM = 1e-3

_ARCSEC = 180.0 / np.pi * 3600.0


def add_listed_sources(document, images, channel):
    """The point sources that the sky model lists beside its pixels: how many there are, and
    the brightest ones of a channel with their places, their flux and their polarization.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    images : astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages
        Of a run with such a list.
    channel : int
    """
    from astroviper.distributed_applications.reports.figure_style import count_text

    document.subsection("Point sources of the sky model")
    n_listed = images.n_listed_sources
    number = span_text(n_listed.min(), n_listed.max())
    text = (
        f"Beside its pixels the sky model lists {count_text(number, 'point sources')}"
    )
    if images.n_channels > 1:
        text += " in each channel" if number.isdigit() else " in a channel"
        text += f" (median {np.median(n_listed):g})"
    document.text(
        f"{text}, at most {images.max_listed_sources} (max_point_sources). Its image in the "
        "image store, SKY_MODEL, does not hold them, the restored images do."
    )
    if not n_listed[channel]:
        document.note(f"The list is empty{images.in_channel(channel)}.")
        return
    _add_tables(document, images, channel)


def _add_tables(document, images, channel):
    """The tables of the places and of the polarization of the brightest listed sources."""
    import pandas as pd

    from astroviper.distributed_applications.reports.figure_style import (
        number_text,
        sky_frame,
    )

    sources = images.listed_sources(channel)
    n_listed = len(sources.places)
    n_shown = min(n_listed, MAX_LISTED_SOURCES)
    flux, places = sources.flux[:, :n_shown], sources.places[:n_shown]
    pixels = sources.pixels[:n_shown]
    # A flux of 0 is not a measured one: nothing was subtracted from the data.
    noise = np.stack(
        [
            np.where(values != 0, images.noise_on_the_sky(channel, label, pixels), 0.0)
            for label, values in zip(images.stokes, flux, strict=True)
        ]
    )
    texts, unit = texts_with_noise(flux.ravel(), noise.ravel(), "Jy")
    texts = np.reshape(texts, flux.shape)
    index = pd.RangeIndex(1, n_shown + 1, name="listed source")
    first = images.first_plane
    frame = sky_frame(images.l, images.m)
    columns = {
        "right ascension, declination": direction_text(
            images, places, _decimals_of_a_direction(images, channel)
        ),
        f"east ({frame.unit})": [number_text(x * frame.factor) for x in places[:, 0]],
        f"north ({frame.unit})": [number_text(x * frame.factor) for x in places[:, 1]],
    }
    if "PRIMARY_BEAM" in images.images:
        level = images.primary_beam(channel).values[tuple(pixels.T)]
        columns["primary beam"] = [
            number_text(value, 3)
            if np.isfinite(value)
            else f"below {images.primary_beam_limit:g}"
            for value in level
        ]
    columns[f"flux {images.stokes[first]} ({unit})"] = texts[first]
    which = "The listed point sources"
    if n_shown < n_listed:
        which = f"The brightest {n_shown} of the {n_listed} listed point sources"
    document.table(
        pd.DataFrame(columns, index=index),
        caption=f"{which}{images.in_channel(channel)}. The places are those of the fit, "
        "between the pixels, the offsets are from the centre of the image. The flux is that "
        "on the sky, not times the primary beam. It is what the run has subtracted from the "
        "data; what the residual holds at this place is not in it, but in the restored "
        "image.",
    )
    others = [k for k in range(len(images.stokes)) if k != first]
    if not others:
        return
    columns = {f"flux {images.stokes[k]} ({unit})": texts[k] for k in others}
    caption = (
        "The polarization of the same sources. A flux of 0 means that nothing above the "
        "level of this plane was there."
    )
    if {"Q", "U"} <= set(images.stokes):
        polarization = _polarization_columns(images, flux, noise)
        if polarization:
            columns |= polarization
            caption += (
                " The linear polarization is a part of the total intensity, given where it "
                f"is above {POLARIZED_TIMES_NOISE:g} times its noise; its angle is that of "
                "the electric field from north through east."
            )
    document.table(pd.DataFrame(columns, index=index), caption=caption)


def _decimals_of_a_direction(images, channel):
    """The decimals of the seconds of a right ascension and declination: the last one of the
    right ascension is at most :data:`_PART_OF_THE_BEAM` of the restoring beam."""
    width = images.cell_size
    if images.beams is not None and images.beam_width(channel) > 0:
        width = images.beam_width(channel)
    # A second of the right ascension is up to 15 arcsec.
    return max(2, int(np.ceil(-np.log10(_PART_OF_THE_BEAM * width * _ARCSEC / 15.0))))


def _polarization_columns(images, flux, noise):
    """The linear polarization of the sources and its angle as columns of a table, empty for
    a source in which it is not clear; ``{}`` if it is clear in none. ``flux`` and ``noise``
    are those of the planes, ``[n_stokes, n_source]``."""
    k_i, k_q, k_u = (images.stokes.index(label) for label in "IQU")
    polarized = np.hypot(flux[k_q], flux[k_u])
    error = np.sqrt(0.5 * (noise[k_q] ** 2 + noise[k_u] ** 2))
    is_clear = polarized > POLARIZED_TIMES_NOISE * np.nan_to_num(error)
    if not is_clear.any():
        return {}
    degrees = np.degrees(0.5 * np.angle(flux[k_q] + 1j * flux[k_u]))
    parts, angles = [], []
    for source, is_told in enumerate(is_clear):
        to_percent = 100.0 / flux[k_i, source]
        parts.append(
            f"{with_noise(to_percent * polarized[source], to_percent * error[source])} %"
            if is_told
            else ""
        )
        turn = np.degrees(0.5 * error[source] / polarized[source]) if is_told else 0.0
        angles.append(
            f"{with_noise(degrees[source], turn)}\N{DEGREE SIGN}" if is_told else ""
        )
    return {"linear polarization": parts, "angle": angles}
