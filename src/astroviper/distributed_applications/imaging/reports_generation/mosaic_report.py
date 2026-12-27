"""Sections of the reports of mosaics: the phase centres with their epochs and integrations,
and the noise at each place of the image.

They read the images, and what the application records as ``return_dict["phase_centers"]``:
an ``xarray.Dataset`` with an entry of the dimension ``phase_center`` for each phase centre
of each Measurement Set that the image uses. The name of the Measurement Set is the coordinate
``measurement_set``:

- ``PHASE_CENTER_RA_DEC`` and ``POINTING_RA_DEC`` ``[phase_center, sky_dir_label]``, rad, with
  the attribute ``frame``: the phase centre, and the mean direction in which the antennas
  point (NaN if it is not known);
- ``FIRST_TIME`` and ``LAST_TIME`` ``[phase_center]``, UTC in seconds from 1970 on;
- ``N_TIME_USED[phase_center, frequency]``, the number of integrations that a channel of the
  image uses, and ``N_TIME_OUTSIDE_IMAGE[phase_center]``, that of the integrations whose
  beams reach the image in no channel;
- the attributes ``n_phase_center_outside_image``, the number of the other phase centres, and
  ``n_time_outside_image``, that of all integrations whose beams reach the image in no
  channel.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from astroviper.distributed_applications.imaging.reports_generation.run_images import (
    all_text,
    and_text,
    plane_name,
    sentence,
    span_text,
)

if TYPE_CHECKING:
    import pandas as pd

# The contours of the primary beam: their levels, dashes, and the names of the dashes.
CONTOURS = (
    (0.8, "-", "solid"),
    (0.5, "--", "dashed"),
    (0.2, "-.", "dash-dotted"),
    (0.1, ":", "dotted"),
)
# With at most so many phase centres each of them has a number in the figure and a row in
# the table.
MAX_NUMBERED_PHASE_CENTERS = 24
# A new epoch starts after a gap of more than so many seconds that is also longer than this
# part of the time from the first integration to the last one.
_EPOCH_GAP, _EPOCH_PART = 12.0 * 3600.0, 0.1
# At most so many epochs have their dates in the figure.
_MAX_DATES = 4
# The area with at most a noise is found for so many steps of the primary beam.
_AREA_STEPS = 400

_DEGREE = np.pi / 180.0
_AREA_UNITS = (
    ("square degrees", _DEGREE**2, 0.1),
    ("square arcmin", (_DEGREE / 60.0) ** 2, 0.1),
    ("square arcsec", (_DEGREE / 3600.0) ** 2, 0.0),
)


class PhaseCenters(NamedTuple):
    """The phase centres of a mosaic on its image (:func:`phase_centers_in_image`).

    Attributes
    ----------
    places : numpy.ndarray, [n_place, 2]
        ``(l, m)`` of the different phase centres in radians, in the order of their first
        integrations.
    entries : pandas.DataFrame
        A row for each phase centre of each Measurement Set: ``measurement_set``; ``place``,
        a row of ``places``; ``epoch``, from 1 on; ``first`` and ``last``, the times of its
        integrations (s); ``outside``, the number of integrations that do not reach the
        image; and ``distance``, that of the mean pointing from the phase centre (rad).
    n_outside_image : int
        The number of the other phase centres, whose beams do not reach the image.
    n_time_outside_image : int
        The number of all integrations whose beams do not reach the image.
    epoch_gap : float
        The gap that starts a new epoch, in seconds.
    n_time_used : numpy.ndarray, [n_entry, n_frequency]
        The number of integrations of each entry that a channel of the data uses.
    has_channels : bool
        Whether the image has these channels too, not Taylor terms.
    """

    places: np.ndarray
    entries: pd.DataFrame
    n_outside_image: int
    n_time_outside_image: int
    epoch_gap: float
    n_time_used: np.ndarray
    has_channels: bool

    @property
    def n_epochs(self):
        """The number of epochs."""
        return int(self.entries["epoch"].max())

    def used(self, channel):
        """The number of integrations of each entry that a channel uses, ``[n_entry]``; for
        Taylor terms the largest number of a channel.

        Parameters
        ----------
        channel : int
        """
        n_time = self.n_time_used
        return n_time[:, channel] if self.has_channels else n_time.max(axis=1)


def phase_centers_in_image(phase_centers, images):
    """Find the phase centres of a mosaic on its image, and their epochs.

    Two phase centres that are less than a pixel apart are one: another Measurement Set or
    another epoch of the same field.

    Parameters
    ----------
    phase_centers : xarray.Dataset
        ``return_dict["phase_centers"]``; see the text of the module.
    images : astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages
        With a reference direction.

    Returns
    -------
    PhaseCenters
    """
    import pandas as pd

    first, last = (
        np.asarray(phase_centers[name].values, dtype=np.float64)
        for name in ("FIRST_TIME", "LAST_TIME")
    )
    lm = _places_in_image(phase_centers["PHASE_CENTER_RA_DEC"], images)
    pointing = _places_in_image(phase_centers["POINTING_RA_DEC"], images)
    place, places = _different_places(lm, first, images.cell_size)
    epoch_gap = max(_EPOCH_GAP, _EPOCH_PART * (last.max() - first.min()))
    entries = pd.DataFrame(
        {
            "measurement_set": phase_centers["measurement_set"].values.astype(str),
            "place": place,
            "epoch": _epochs(first, last, epoch_gap),
            "first": first,
            "last": last,
            "outside": phase_centers["N_TIME_OUTSIDE_IMAGE"].values,
            "distance": np.hypot(*(pointing - lm).T),
        }
    )
    n_time_used = phase_centers["N_TIME_USED"].transpose("phase_center", "frequency")
    return PhaseCenters(
        places,
        entries,
        phase_centers.attrs["n_phase_center_outside_image"],
        phase_centers.attrs["n_time_outside_image"],
        epoch_gap,
        n_time_used.values,
        images.axis == "frequency",
    )


def _epochs_of_places(centers, channel):
    """The epochs in which a channel uses each phase centre: ``{epochs: [places]}``, with
    the epochs as a tuple, those with the most phase centres first."""
    entries = centers.entries[centers.used(channel) > 0]
    groups = {}
    for place, epochs in entries.groupby("place")["epoch"]:
        groups.setdefault(tuple(sorted(set(epochs))), []).append(int(place))
    return dict(sorted(groups.items(), key=lambda item: -len(item[1])))


def _places_in_image(directions, images):
    """``(l, m)`` in radians, ``[n, 2]``, of directions ``[phase_center, sky_dir_label]``
    (rad) in an image."""
    from astropy.coordinates import SkyCoord

    from astroviper.processing_functions.coordinates.coordinate_transforms import (
        sin_project,
    )

    centre, frame = images.centre
    values = directions.transpose("phase_center", "sky_dir_label").values
    given = str(directions.attrs.get("frame", frame)).lower()
    if given != frame:
        sky = SkyCoord(*values.T, unit="rad", frame=given).transform_to(frame)
        values = np.stack([sky.spherical.lon.rad, sky.spherical.lat.rad], axis=-1)
    return sin_project(centre, values)


def _different_places(lm, first, tolerance):
    """The number of the place of each entry ``[n, 2]``, and the places in the order of
    their first integrations. Entries that are at most ``tolerance`` apart have one."""
    from scipy.spatial import cKDTree

    order = np.argsort(first, kind="stable")
    near = cKDTree(lm[order]).query_ball_point(lm[order], tolerance)
    earliest = np.array([min(entries) for entries in near])
    chosen, number = np.unique(earliest, return_inverse=True)
    place = np.empty(len(lm), dtype=int)
    place[order] = number
    return place, lm[order][chosen]


def _epochs(first, last, gap):
    """The number of the epoch of each entry, from 1 on: a new one starts after a time of
    more than ``gap`` seconds without an integration."""
    order = np.argsort(first, kind="stable")
    ends = np.maximum.accumulate(last[order])
    epoch = np.empty(len(first), dtype=int)
    epoch[order] = 1 + np.cumsum(
        np.concatenate([[0], first[order][1:] - ends[:-1] > gap])
    )
    return epoch


# --------------------------------------------------------------------------------------
# The summary
# --------------------------------------------------------------------------------------


def phase_center_rows(images):
    """The rows on the phase centres of a mosaic for the table of
    :func:`~astroviper.distributed_applications.imaging.reports_generation.summary_report.add_summary`;
    ``[]`` for another image.

    Parameters
    ----------
    images : RunImages
    """
    from astroviper.distributed_applications.reports.figure_style import count_text

    centers = images.phase_centers
    if centers is None:
        return []
    text = f"{len(centers.places):,}"
    if centers.n_epochs > 1:
        text += f", observed in {centers.n_epochs} epochs"
    if centers.n_outside_image:
        text += (
            f"; the beams of {centers.n_outside_image:,} more do not reach the image"
        )
    n_used = centers.n_time_used.sum(axis=0)
    fewest, most = (f"{int(number):,}" for number in (n_used.min(), n_used.max()))
    integrations = f"{span_text(fewest, most)} used"
    if fewest != most:
        integrations += " in a channel"
    n_sets = centers.entries["measurement_set"].nunique()
    integrations += f", of {count_text(n_sets, 'Measurement Sets')}"
    n_outside = centers.n_time_outside_image
    if n_outside:
        integrations += f"; {n_outside:,} left out, whose beams do not reach the image"
    return [("Phase centres", text), ("Integrations", integrations)]


def area_rows(images, channel):
    """The row on the area of a mosaic for the table of
    :func:`~astroviper.distributed_applications.imaging.reports_generation.summary_report.add_summary`;
    ``[]`` for another image, or without the primary beam.

    Parameters
    ----------
    images : RunImages
    channel : int
    """
    from astroviper.distributed_applications.reports.figure_style import number_text

    if images.phase_centers is None or not _has_primary_beam(images, channel):
        return []
    level, area = _area_of_levels(images, channel)
    unit, factor = _area_unit(area[-1])
    half = float(np.interp(-0.5, -level, area))
    return [
        (
            "Area",
            f"{number_text(half / factor, 3)} {unit} of the image have at most twice "
            "the smallest noise",
        )
    ]


def _has_primary_beam(images, channel):
    """Whether the primary beam of a channel was kept and reaches the limit somewhere."""
    if "PRIMARY_BEAM" not in images.images:
        return False
    return bool((images.primary_beam(channel) > 0).any())


def _area_of_levels(images, channel):
    """Levels of the primary beam from its largest value down to the limit of the run, and
    the area on the sky (sr) where the primary beam is not below each of them."""
    primary_beam = images.primary_beam(channel).values
    l, m = (axis.astype(np.float32) for axis in (images.l, images.m))  # noqa: E741
    n = np.sqrt(np.maximum(1.0 - l[:, None] ** 2 - m**2, 1e-6))
    low, high = (float(extreme(primary_beam)) for extreme in (np.nanmin, np.nanmax))
    area, edges = np.histogram(
        primary_beam,
        _AREA_STEPS,
        # Narrower steps than the precision of the primary beam have no meaning.
        (min(low, 0.999 * high), high),
        weights=images.cell_size * abs(float(images.m[1] - images.m[0])) / n,
    )
    return edges[::-1], np.concatenate([[0.0], np.cumsum(area[::-1])])


def _area_unit(area):
    """The name and the size (sr) of the unit in which an area has a short number."""
    return next(
        (name, size) for name, size, smallest in _AREA_UNITS if area >= smallest * size
    )


# --------------------------------------------------------------------------------------
# The phase centres
# --------------------------------------------------------------------------------------


def add_phase_centers(document, images, channel):
    """The primary beam of a mosaic with its phase centres, and a table of the epochs or,
    for a few phase centres, of each of them.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    images : astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages
        With ``phase_centers``.
    channel : int
        The channel of the picture and of the numbers of integrations.
    """
    from astroviper.distributed_applications.reports.figure_style import duration_text
    from astroviper.distributed_applications.reports.report import guarded

    document.subsection("The phase centres")
    if _has_primary_beam(images, channel):
        guarded(
            document,
            "The figure of the phase centres",
            _add_map_of_phase_centers,
            images,
            channel,
        )
    elif "PRIMARY_BEAM" in images.images:
        document.note(f"There is no primary beam{images.in_channel(channel)}.")
    else:
        document.note("The primary beam was not kept (primary_beam).")
    centers = images.phase_centers
    integrations = (
        "The integrations are those of all Measurement Sets that the image uses"
        f"{images.in_channel(channel)}."
    )
    if centers.n_epochs > 1 or len(centers.places) > MAX_NUMBERED_PHASE_CENTERS:
        caption = integrations
        if centers.n_epochs > 1:
            gap = duration_text(centers.epoch_gap)
            caption = (
                "The epochs of the observation. A gap of more than "
                f"{gap} starts a new one. {integrations}"
            )
        document.table(_table_of_epochs(centers, channel), caption=caption)
    if len(centers.places) <= MAX_NUMBERED_PHASE_CENTERS:
        document.table(
            _table_of_places(images, channel),
            caption="The phase centres, in the order of their first integrations. "
            f"{integrations}",
        )
    document.text(_pointing_text(centers))


def _add_map_of_phase_centers(document, images, channel):
    """The restored image and the primary beam, this with the phase centres."""
    from astroviper.distributed_applications.imaging.reports_generation.imaging_report import (
        subtitle_of,
    )
    from astroviper.distributed_applications.reports.figure_style import (
        count_text,
        number_text,
    )
    from astroviper.distributed_applications.reports.report_plots import (
        end_of_scale,
        plot_phase_centers,
    )

    centers = images.phase_centers
    level = images.planes("PRIMARY_BEAM", channel, images.stokes[0])
    contours, words = [], []
    for value, dash, name in CONTOURS:
        if float(level.min()) < value < float(level.max()):
            contours.append((level, (value,), dash))
            words.append(f"{value:g} ({name})")
    panels = [
        {
            "plane": level,
            "title": "Primary beam of the mosaic",
            "quantity": "Primary beam",
            "unit": "",
            "signed": False,
            "limit": 1.0,
            "contours": contours,
        }
    ]
    if images.restored in images.images:
        label = images.stokes[images.first_plane]
        noise = images.noise_of_restored(channel, [label])
        plane = images.planes(images.restored, channel, label)
        # A corrected image has no value beyond the limit of the primary beam.
        lowest = images.primary_beam_limit if images.corrected else 0.0
        panels.insert(
            0,
            {
                "plane": plane,
                "title": f"Restored image, {plane_name(label)}",
                "stretch": "asinh",
                "noise": noise if np.isfinite(noise) else None,
                # The contour at 0.5 of the primary beam is where the noise is twice the
                # smallest one.
                "limit": end_of_scale(plane, images.relative_noise(channel)) or None,
                "contours": [line for line in contours if line[1][0] > lowest],
            },
        )
    epochs = _epochs_of_places(centers, channel)
    n_drawn = sum(len(places) for places in epochs.values())
    has_numbers = len(centers.places) <= MAX_NUMBERED_PHASE_CENTERS
    explanation = [
        "The primary beam of the mosaic is its smallest noise divided by the noise at the "
        "place."
    ]
    explanation.append(
        f"Its contours: {and_text(words)}."
        if words
        else f"It is nowhere below {number_text(float(level.min()), 3)} in the image."
    )
    if bool((level < images.primary_beam_limit).any()):
        explanation.append(
            f"The run images the sky down to {images.primary_beam_limit:g}."
        )
    if has_numbers:
        explanation.append("Numbers: the order in which they were observed.")
    for n_left, why in (
        (len(centers.places) - n_drawn, "that only other channels use"),
        (centers.n_outside_image, "whose beams do not reach the image"),
    ):
        if n_left:
            explanation.append(
                f"{count_text(n_left, 'phase centres')} {why} "
                f"{'are' if n_left > 1 else 'is'} not drawn."
            )
    if 1 < centers.n_epochs <= _MAX_DATES:
        days = [
            f"{epoch}: {_day(times.min())}"
            for epoch, times in centers.entries.groupby("epoch")["first"]
        ]
        explanation.append(f"First day of epoch {and_text(days)}.")
    document.figure(
        plot_phase_centers(
            panels,
            images.l,
            images.m,
            [
                {
                    "places": centers.places[places],
                    "name": _name_of_group(of_epochs, len(places), centers.n_epochs),
                    "numbers": [str(place + 1) for place in places]
                    if has_numbers
                    else [],
                }
                for of_epochs, places in epochs.items()
            ],
            "The phase centres of the mosaic",
            subtitle_of(images, sentence(images.channel_text(channel))),
            " ".join(explanation),
        ),
        "phase_centres",
    )


def _name_of_group(epochs, n_places, n_epochs):
    """What tells the phase centres that were observed in ``epochs`` from the others, for
    the legend or the title of an image."""
    from astroviper.distributed_applications.reports.figure_style import count_text

    centres = count_text(n_places, "phase centres")
    if n_epochs == 1:
        return centres
    if len(epochs) == n_epochs:
        return f"{sentence(all_text(n_epochs, 'epochs'))}: {centres}"
    if len(epochs) == 1:
        return f"Epoch {epochs[0]}: {centres}"
    return f"Epochs {and_text([str(n) for n in epochs])}: {centres}"


def _day(time):
    """The day of a time in seconds from 1970 on."""
    from astropy.time import Time

    return Time(time, format="unix", scale="utc").strftime("%Y-%m-%d")


def _table_of_epochs(centers, channel):
    """A row for each epoch: when it was observed, and how much of it a channel uses."""
    import pandas as pd

    from astroviper.distributed_applications.imaging.reports_generation.summary_report import (
        time_range_text,
    )

    entries = centers.entries.assign(used=centers.used(channel))
    rows = {}
    for epoch, of_epoch in entries.groupby("epoch"):
        used = of_epoch.groupby("place")["used"].sum()
        rows[epoch] = {
            "observed": time_range_text(
                of_epoch["first"].min(), of_epoch["last"].max()
            ),
            "Measurement Sets": of_epoch["measurement_set"].nunique(),
            "phase centres": of_epoch["place"].nunique(),
            "integrations used": int(of_epoch["used"].sum()),
            "of each phase centre": span_text(used.min(), used.max()),
            "integrations left out": int(of_epoch["outside"].sum()),
        }
    table = pd.DataFrame.from_dict(rows, orient="index").rename_axis("epoch")
    return _without_a_column_of_zeros(table)


def _without_a_column_of_zeros(table):
    """The table without the integrations that were left out, if there are none."""
    if table["integrations left out"].any():
        return table
    return table.drop(columns="integrations left out")


def _table_of_places(images, channel):
    """A row for each phase centre."""
    import pandas as pd

    from astroviper.distributed_applications.imaging.reports_generation.imaging_report import (
        direction_text,
    )

    centers = images.phase_centers
    entries = centers.entries.assign(used=centers.used(channel)).groupby("place")
    table = pd.DataFrame(
        {
            "right ascension, declination": direction_text(images, centers.places),
            "epochs": [
                ", ".join(str(n) for n in sorted(set(epochs)))
                for _, epochs in entries["epoch"]
            ],
            "integrations used": entries["used"].sum().to_numpy(),
            "integrations left out": entries["outside"].sum().to_numpy(),
        },
        index=pd.Index(range(1, len(centers.places) + 1), name="number"),
    )
    if centers.n_epochs == 1:
        table = table.drop(columns="epochs")
    if "PRIMARY_BEAM" in images.images:
        table["primary beam"] = _values_at(images, channel, centers.places)
    return _without_a_column_of_zeros(table)


def _values_at(images, channel, places):
    """The primary beam of a channel at the pixels next to ``places``, as texts."""
    from astroviper.distributed_applications.reports.figure_style import number_text

    level = images.planes("PRIMARY_BEAM", channel, images.stokes[0]).values
    texts = []
    for place in places:
        pixel = [
            int(np.argmin(np.abs(axis - offset)))
            for axis, offset in zip((images.l, images.m), place, strict=True)
        ]
        is_inside = all(
            abs(axis[index] - offset) <= images.cell_size
            for axis, index, offset in zip(
                (images.l, images.m), pixel, place, strict=True
            )
        )
        value = number_text(level[tuple(pixel)], 3)
        texts.append(value if is_inside else "outside of the image")
    return texts


def _pointing_text(centers):
    """How far the antennas point from the phase centres, a sentence."""
    from astroviper.distributed_applications.reports.figure_style import (
        angle_unit,
        number_text,
    )

    distance = centers.entries["distance"]
    if distance.isna().all():
        return "The directions in which the antennas point are not known."
    farthest = float(distance.max())
    unit, factor = angle_unit(max(farthest, 1e-9), beam=True)
    text = (
        "The mean direction of the antennas in the integrations of a phase centre is at "
        f"most {number_text(farthest * factor, 3)} {unit} from it."
    )
    unknown = centers.entries[distance.isna()]["place"].nunique()
    if unknown:
        text += f" It is not known for {unknown} of the phase centres."
    return text


# --------------------------------------------------------------------------------------
# The noise
# --------------------------------------------------------------------------------------


def add_noise_map(document, images, channel, statistics):
    """The noise at each place of a mosaic: the noise that the weights give, divided by the
    primary beam; and the area with at most this noise. For a run that got a
    ``restoring_beam`` the noise is multiplied by the factor by which the change to this
    beam changes the noise of the residual.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    images : astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages
        With ``phase_centers``.
    channel : int
    statistics : dict
        ``return_dict["image_statistics"]`` of the run. Without the calculated noise
        (``sensitivity``) the noise of the residual takes its place.
    """
    from astroviper.distributed_applications.imaging.reports_generation.imaging_report import (
        statistic_of,
    )
    from astroviper.distributed_applications.reports.figure_style import number_text
    from astroviper.distributed_applications.reports.report_plots import (
        plot_noise_of_a_mosaic,
    )

    if not _has_primary_beam(images, channel):
        return  # The section on the phase centres has a note.
    first = images.first_plane
    label = plane_name(images.stokes[first])
    of_residual = np.array(
        [images.noise_of_residual(channel, [name]) for name in images.stokes]
    )
    noise = statistic_of(statistics, "sky_residual", "sensitivity", channel)
    source = "The noise that the weights of the visibilities give"
    if noise is None or not noise[first] > 0:
        noise = of_residual
        source = "The noise of the residual (the calculated one was not recorded)"
    if images.has_own_noise(channel):
        of_restored = [
            images.noise_of_restored(channel, [name]) for name in images.stokes
        ]
        with np.errstate(divide="ignore", invalid="ignore"):
            change = of_restored / of_residual
        noise = noise * change
        source += (
            f", times {number_text(change[first], 3)} for the change of the residual to "
            "the restoring beam that the run got"
        )
    if not noise[first] > 0:
        document.note("The noise of the mosaic is not known.")
        return
    primary_beam = images.primary_beam(channel)
    level, area = _area_of_levels(images, channel)
    unit, factor = _area_unit(area[-1])
    contours, lines, words = [], [], []
    for value, dash, name in CONTOURS:
        if level[-1] < value < level[0]:
            contours.append((primary_beam, (value,), dash))
            lines.append((noise[first] / value, dash))
            words.append(f"{number_text(1.0 / value)} ({name})")
    explanation = f"{source}, divided by the primary beam of the mosaic."
    if images.why_noise_is_unknown(channel):
        explanation += (
            " It is the noise at the beam of the point spread function, not at the "
            "restoring beam that the run got."
        )
    if words:
        explanation += (
            f" Contours and vertical lines: {and_text(words)} times the smallest noise."
        )
    document.figure(
        plot_noise_of_a_mosaic(
            {
                "plane": np.float32(noise[first]) / primary_beam,
                "title": f"Noise of {label}",
                "quantity": "Noise",
                "limit": noise[first] / level[-1],
                "contours": contours,
            },
            images.l,
            images.m,
            (noise[first] / level, area / factor),
            lines,
            f"The noise of {label} at each place of the mosaic",
            sentence(images.channel_text(channel)),
            explanation,
            area_unit=unit,
        ),
        "noise_map",
    )
    others = [
        f"{number_text(value / noise[first], 3)} in {plane_name(name)}"
        for index, (name, value) in enumerate(zip(images.stokes, noise, strict=True))
        if index != first and np.isfinite(value)
    ]
    if others:
        document.text(
            f"The noise of the other planes as a multiple of this one: {and_text(others)}."
        )
