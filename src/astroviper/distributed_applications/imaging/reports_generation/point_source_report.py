"""What a report tells about the point sources that the sky model lists beside its pixels
(:mod:`~astroviper.processing_functions.visibility_prediction.point_source_list`): a row of
the summary, the tables of the brightest ones, and their errors against a true sky."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from astroviper.distributed_applications.imaging.reports_generation.imaging_report import (
    POLARIZED_TIMES_NOISE,
    direction_text,
    texts_with_noise,
    with_noise,
)
from astroviper.distributed_applications.imaging.reports_generation.run_images import (
    plane_name,
    span_text,
    times_noise_text,
)

# At most this many of the listed point sources in the tables, the brightest ones.
MAX_LISTED_SOURCES = 20
# The place of a source is known to about the width of the beam over twice its signal to
# noise: the last digit of its direction is at most this part of the width.
_PART_OF_THE_BEAM = 1e-3

# A listed source stands for a true one that is at most so many beams away.
_REACH_OF_A_SOURCE = 0.5

_ARCSEC = 180.0 / np.pi * 3600.0


def listed_source_rows(images, channel):
    """The numbers of the listed point sources, for the table of
    :func:`~astroviper.distributed_applications.imaging.reports_generation.summary_report.add_summary`;
    ``[]`` for a run without a list.

    Parameters
    ----------
    images : astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages
    channel : int
        That of the other numbers.
    """
    from astroviper.distributed_applications.reports.figure_style import (
        brightness_text,
        count_text,
    )

    if not images.max_listed_sources:
        return []
    n_listed = images.n_listed_sources
    is_the_same = n_listed.min() == n_listed.max()
    text = f"{count_text(n_listed[channel], '')} beside its pixels"
    if images.n_channels > 1 and is_the_same:
        text += " in each channel"
    if n_listed[channel]:
        flux = images.flux_of_listed_sources[channel]
        plane = plane_name(images.stokes[images.first_plane])
        text += f", together {brightness_text(flux, 'Jy')} of {plane} on the sky"
    if not is_the_same:
        text += f"; {span_text(n_listed.min(), n_listed.max())} in a channel"
    return [("Point sources of the model", text)]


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
    if not number.isdigit():
        text += f" in a channel (median {np.median(n_listed):g})"
    elif images.n_channels > 1:
        text += " in each channel"
    text += f", at most {images.max_listed_sources} (max_point_sources). "
    if images.has_list_in_model:
        text += (
            "The images of the model in this report and its flux have them, too, in the "
            "nearest pixels and times the primary beam. SKY_MODEL in the image store has "
            "only what is on the pixels, and the restored images have both."
        )
    elif "SKY_MODEL" in images.images:
        text += (
            "The run did not keep the primary beam, with which their flux is multiplied in "
            "an image: the images of the model in this report and its flux are without them."
        )
    document.text(text.rstrip())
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


class ListedAndTrue(NamedTuple):
    """The listed point sources of a channel beside the true ones that they stand for: each
    has the brightest true point source at most half a beam away that no source before it in
    the list has. The fluxes are those on the sky in Jy, NaN without a true source."""

    #: ``[n_stokes, n_listed]``, with 0 where nothing was subtracted in a plane.
    listed: np.ndarray
    #: ``[n_stokes, n_listed]``
    true: np.ndarray
    #: ``[n_stokes, n_listed]``, that of the listed ones; NaN if it is not known.
    noise: np.ndarray
    #: ``[n_listed]``, how far the two are from each other in beams.
    distance: np.ndarray
    #: The number of the true point sources that are clearly above the noise.
    n_bright: int
    #: How many of these are in the list.
    n_bright_listed: int

    @property
    def is_known(self):
        """Which of the listed sources stand for a true one, ``[n_listed]`` of bool."""
        return np.isfinite(self.distance)

    @property
    def errors(self):
        """The errors of the fluxes in Jy, ``[n_stokes, n_listed]``: NaN in a plane in which
        nothing was subtracted."""
        return np.where(self.listed != 0, self.listed - self.true, np.nan)


def compare_listed_sources(comparison, planes, channel):
    """The listed point sources of a channel beside the true ones.

    Parameters
    ----------
    comparison : astroviper.distributed_applications.imaging.reports_generation.known_sky_report.KnownSkyComparison
        Of a run with such a list.
    planes : xarray.Dataset
        The comparison of the ``channel``.
    channel : int

    Returns
    -------
    ListedAndTrue
    """
    listed = comparison.listed_sources(channel)
    true, is_bright = _true_sources(comparison, planes, channel)
    size = np.abs(true.flux[comparison.first_plane])
    width = comparison.beam_width(channel)
    of_true = np.full((len(comparison.stokes), len(listed.places)), np.nan)
    distance = np.full(len(listed.places), np.nan)
    is_free = size > 0
    for number, place in enumerate(listed.places):
        away = np.hypot(*(true.places - place).T) / width
        is_near = is_free & (away <= _REACH_OF_A_SOURCE)
        if is_near.any():
            partner = np.argmax(np.where(is_near, size, -1.0))
            of_true[:, number] = true.flux[:, partner]
            distance[number] = away[partner]
            is_free[partner] = False
    noise = [
        comparison.noise_on_the_sky(channel, label, listed.pixels)
        for label in comparison.stokes
    ]
    return ListedAndTrue(
        listed.flux,
        of_true,
        np.array(noise),
        distance,
        np.count_nonzero(is_bright),
        np.count_nonzero(is_bright & ~is_free),
    )


def _true_sources(comparison, planes, channel):
    """The point sources of the true sky with their flux on the sky, as
    :class:`~astroviper.processing_functions.image_analysis.known_sky_comparison.KnownPointSources`,
    and which of them are clearly above the noise of the image. They are those of its list, or
    else its brightest compact sources, each with its brightness with the beam."""
    from astroviper.distributed_applications.imaging.reports_generation.known_sky_report import (
        at_exact_places,
        faintest_source,
    )
    from astroviper.processing_functions.image_analysis.known_sky_comparison import (
        KnownPointSources,
    )

    sources = comparison.known_point_sources(channel)
    is_compact = sources is None
    if is_compact:
        compact, _ = comparison.known_sources(channel)
        (flux,), places = at_exact_places(
            comparison, planes, channel, compact, ["KNOWN_SKY"]
        )
        sources = KnownPointSources(flux, places, compact)
    pixels = tuple(sources.pixels.T)
    faintest = faintest_source(comparison, channel, float(planes["PEAK"]))
    if np.ndim(faintest):
        faintest = faintest.transpose("l", "m").values[pixels]
    if comparison.is_apparent:
        on_the_sky = 1.0 / comparison.primary_beam(channel).values[pixels]
        faintest = faintest * on_the_sky
        if is_compact:
            sources = sources._replace(flux=sources.flux * on_the_sky)
    # A comparison with NaN, a place without a primary beam, is false.
    return sources, np.abs(sources.flux[comparison.first_plane]) > faintest


def _text_on_the_errors(comparison):
    """How many of the true point sources are listed, and the errors of their fluxes."""
    from astroviper.distributed_applications.imaging.reports_generation.known_sky_report import (
        BRIGHT_TIMES_NOISE,
    )
    from astroviper.distributed_applications.reports.figure_style import (
        count_text,
        part_text,
    )

    found = comparison.listed_and_true
    has_noise = not comparison.is_without_noise and np.isfinite(found.noise).any()
    level = f"above {times_noise_text(BRIGHT_TIMES_NOISE)}"
    text = (
        f"{found.n_bright_listed} of the {found.n_bright} true ones "
        f"{level if has_noise else 'that are clearly above 0'}"
    )
    n_others = np.count_nonzero(~found.is_known)
    if n_others:
        text += f"; {count_text(n_others, 'listed ones')} without a true one within half a beam"
    if not np.isfinite(found.errors).any():
        return text
    # As multiples of the noise, or as parts of the flux of the first plane.
    unit = found.noise if has_noise else np.abs(found.true[comparison.first_plane])
    errors = np.abs(found.errors) / unit
    largest = np.unravel_index(np.nanargmax(errors), errors.shape)
    rms = np.sqrt(np.nanmean(errors**2))
    in_words = times_noise_text if has_noise else part_text
    plane = plane_name(comparison.stokes[largest[0]])
    text += (
        f"; the errors of their fluxes are {in_words(rms)} (rms), at most "
        f"{in_words(errors[largest])} (source {largest[1] + 1} in {plane})"
    )
    return text


def true_sky_rows(comparison):
    """The listed point sources against the true ones, for the table of
    :func:`~astroviper.distributed_applications.imaging.reports_generation.summary_report.add_summary`;
    ``[]`` for a run without a list.

    Parameters
    ----------
    comparison : astroviper.distributed_applications.imaging.reports_generation.known_sky_report.KnownSkyComparison
    """
    if comparison.listed_and_true is None:
        return []
    return [("Listed point sources", _text_on_the_errors(comparison))]


def add_errors_of_listed_sources(document, comparison):
    """The fluxes and the places of the brightest listed point sources against the true
    ones, in the channel with the most flux.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    comparison : astroviper.distributed_applications.imaging.reports_generation.known_sky_report.KnownSkyComparison
        Of a run with such a list.
    """
    import pandas as pd

    from astroviper.distributed_applications.reports.figure_style import (
        columns_in_one_unit,
        part_unit,
    )

    channel, found = comparison.brightest, comparison.listed_and_true
    document.subsection("The listed point sources against the true sky")
    document.text(
        f"Listed{comparison.in_channel(channel)}: {_text_on_the_errors(comparison)}. An "
        "error counts in a plane in which the run has subtracted a source."
    )
    n_shown = min(len(found.distance), MAX_LISTED_SOURCES)
    if not n_shown:
        return
    first = comparison.first_plane
    listed, true, noise, errors = (
        values[first, :n_shown]
        for values in (found.listed, found.true, found.noise, found.errors)
    )
    part = errors / np.abs(true)
    factor, unit = part_unit(np.nanmax(np.abs(part), initial=0.0))
    label = comparison.stokes[first]
    columns = {
        **columns_in_one_unit(
            {f"true flux {label}": true, f"listed flux {label}": listed}, "Jy"
        ),
        f"difference / true flux ({unit})": factor * part,
    }
    if np.isfinite(noise).any() and not comparison.is_without_noise:
        columns["difference / noise"] = errors / noise
    columns["distance (% of the beam)"] = 100.0 * found.distance[:n_shown]
    document.table(
        pd.DataFrame(
            columns, index=pd.RangeIndex(1, n_shown + 1, name="listed source")
        ),
        caption="The listed point sources with the numbers of their first table, each "
        "beside the brightest true point source at most half a beam away that no source "
        "before it has. The flux is that on the sky, not times the primary beam.",
    )
