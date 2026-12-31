"""The report that compares several runs of the same data, for example with and without a
correction: the same parts of their images beside each other with one scale of colors,
against the true sky or against the image of the first run."""

from __future__ import annotations

import functools
import itertools
import os
from typing import NamedTuple

import numpy as np
from xarray.backends import BackendArray

from astroviper.distributed_applications.imaging.reports_generation import (
    imaging_report,
    known_sky_report,
    method_report,
)
from astroviper.distributed_applications.imaging.reports_generation.imaging_report import (
    TEXT_ON_THE_NOISE_OF_A_LENGTH,
)
from astroviper.distributed_applications.imaging.reports_generation.run_images import (
    RunImages,
    and_text,
    chunks_along,
    frequency_range_text,
    plane_name,
    planes_text,
    sentence,
    times_noise_text,
)
from astroviper.distributed_applications.reports.report import (
    file_name,
    guarded,
    parameter_text,
)
from astroviper.processing_functions.image_analysis.known_sky_comparison import (
    LINEAR_POLARIZATION,
    compare_with_image,
    comparison_of_region,
    known_sky_error_statistics,
)

# At most this many runs are the columns of a figure; more get further figures.
MAX_RUNS_IN_A_FIGURE = 3
# Runs of the same data whose restoring beams agree within this part have the same noise. One
# with larger errors measures more of it.
_SAME_BEAM = 0.05
_CORRECTED = "SKY_RESTORED_PRIMARY_BEAM_CORRECTED"
# What stands for the value of a parameter that a run did not have, and for one of a run
# that did not record its parameters.
_NOT_GIVEN, _NOT_RECORDED = object(), object()
# The text of what a run does not tell, and that of the rows that the summary of a run
# leaves out for another reason.
_NOT_KNOWN = "not known"
_LEFT_OUT = {
    "Channels without data": "none",
    "Noise of the restored image": "that of the residual",
    "Point sources of the model": "none beside its pixels",
    "Fit of the point sources": "none",
}
# The parameters that do not change the image.
_OF_THE_OUTPUT = {"image_store", "overwrite", "report", "report_known_sky_image"}
# A plane of the true sky with the beam that is nowhere above this part of the peak is taken
# for 0: that is the rounding of the convolution, whose images can be of single precision.
_ROUNDING = 1e-7
_TEXT_ON_LINEAR_POLARIZATION = (
    "Linear polarization: the length of the difference of the two vectors (Q, U), divided by "
    "the same peak."
)


def compare_runs_report(
    return_dicts,
    names,
    known_sky_image=None,
    report="html",
    path=None,
    figure_formats=("png",),
    figure_channel=None,
):
    """Make the report that compares several runs that made cubes of the same data.

    The sections are:

    1. a summary: the largest and the rms error of each run in a figure and a table;
    2. the images: the region with the emission, and in a wide image also the brightest
       source and the brightest extended one. Each shows first the true sky with the beam,
       and then the runs beside each other: the restored image, and the errors of the total
       intensity, of the linear polarization and of Stokes V, or of each plane of an image
       that has no Q and U. A row has one scale of colors, the same in all figures;
    3. what is different between the runs: the corrections, the method, the results, the work
       and the parameters.

    Without a known sky the images are the restored ones, their differences from that of the
    first run, and the residuals.

    The images are compared as the brightness on the sky, each corrected for the primary beam
    of its own run. For a run that kept only the image that is not corrected, the corrected
    one is made from it, the model and the primary beam
    (:func:`~astroviper.processing_functions.imaging.imaging_conclude.primary_beam_correction.correct_restored_image`).

    The runs are compared in the same places: in the channels that have data in all of them,
    and at the pixels where each of them has a value and a primary beam that is not below the
    largest one of their limits. The errors over the channels are those of the channels in
    which the true sky is bright enough in every run. Runs of the same data whose restoring
    beams agree within 5 % have one noise, the smallest one of theirs: the errors of a run
    would make its own noise larger, and themselves smaller as multiples of it.

    The runs are read one after the other, with the images of one channel in memory at a time.

    Parameters
    ----------
    return_dicts : list of dict
        Of :func:`~astroviper.distributed_applications.imaging.image_cube_single_field.image_cube_single_field`,
        or of another application whose dict has the same ``"report_arguments"``. The images
        have the same pixels, channels and Stokes planes.
    names : list of str
        A short name of each run, for the columns of the figures.
    known_sky_image : str, optional
        As for
        :func:`~astroviper.distributed_applications.imaging.reports_generation.image_cube_single_field_report.image_cube_single_field_report`.
    report : str, optional
        ``"html"`` (default), ``"pdf"`` or ``"notebook"``.
    path : str, optional
        The file to write. ``None`` (default): ``<name>_compared.html`` or
        ``<name>_compared.pdf`` next to the image store of the first run.
    figure_formats : sequence of {"png", "pdf"}, optional
        The files that are written of each figure. Default ``("png",)``.
    figure_channel : int, optional
        Zero-based image channel for the figures, their tables and the results of each run.
        It must have data in every run. By default the channel with the most flux in the
        true sky is shown, or in the model of the first run without a true sky. The summary
        uses the same channels for every choice of ``figure_channel``.

    Returns
    -------
    str or None
        The path of the report, ``None`` for ``"notebook"``.

    Raises
    ------
    ValueError
        If there are fewer than two runs or not one name for each, if two runs have the same
        name, if the images of the runs do not have the same pixels, channels and Stokes
        planes, if a run did not keep its restored image, if no channel has data in all runs,
        if ``figure_channel`` cannot be shown, or if a run cannot be compared.
    """
    import datetime
    import time

    from astroviper.distributed_applications.reports.report import (
        Report,
        report_name,
    )

    start = time.time()
    # A name can be broken into lines anywhere.
    names = [" ".join(str(name).split()) for name in names]
    if len(names) < 2 or not len(names) == len(return_dicts) == len(set(names)):
        raise ValueError(
            "Two or more runs are compared, each with a name of its own; got "
            f"{len(return_dicts)} runs with the names {names}."
        )
    opened = [_open(return_dict) for return_dict in return_dicts]
    _check_runs(opened, names)
    # All runs are compared in the same channels: those with data in each of them.
    without_data = sorted(
        {k for run in opened for k in run.images.channels_without_data}
    )
    n_channels = opened[0].images.n_channels
    if figure_channel is not None and (
        isinstance(figure_channel, bool)
        or not isinstance(figure_channel, (int, np.integer))
        or not 0 <= figure_channel < n_channels
        or figure_channel in without_data
    ):
        missing = set(without_data)
        available = [k for k in range(n_channels) if k not in missing]
        raise ValueError(
            f"figure_channel={figure_channel!r} cannot be shown. "
            f"Channels with data in every run are {available}."
        )
    if len(without_data) == n_channels:
        raise ValueError("No channel has data in all runs.")
    title = opened[0].title
    arguments = return_dicts[0]["report_arguments"]
    if report == "notebook":
        path = None
    elif path is None:
        path = f"{report_name(arguments['image_store'])}_compared.{report}"
    fft_options = {
        name: arguments[name] for name in ("fft_backend", "processing_function_threads")
    }
    with_residual = [
        number
        for number, run in enumerate(opened)
        if "SKY_RESIDUAL" in run.images.images
    ]
    is_simulated = known_sky_image is not None
    images = [
        _on_the_sky(run, without_data, is_simulated, fft_options) for run in opened
    ]
    shared = _what_is_shared(
        opened, names, [of_run for of_run, _ in images], without_data
    )
    # Anchor the summary sample of a large cube to the same channel even
    # when the figures show a channel outside that sample.
    reference_channel = None
    if not is_simulated:
        reference_channel = images[0][0].channel_with_the_most(
            opened[0].flux_of_the_channels()
        )
    layout, runs = None, []
    for number in range(len(names)):
        # A run is released before the next one is read.
        layout, run = _look_at(
            opened.pop(0),
            *images.pop(0),
            number,
            names,
            layout,
            known_sky_image,
            shared,
            with_residual,
            fft_options,
            reference_channel,
            figure_channel,
        )
        runs.append(run)
    if layout.first is not None:
        layout.first.release_planes()

    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    with Report(
        f"{len(names)} runs compared. {title}",
        report,
        path,
        subtitle=f"compare_runs, report made {stamp}.",
        figure_formats=figure_formats,
    ) as document:
        guarded(document, "The summary", _add_summary, layout, runs, shared)
        guarded(document, "The images", _add_images, layout, runs, shared)
        guarded(document, "The differences", _add_differences, runs, shared)
        document.subsection("This report")
        document.text(f"Making this report took {time.time() - start:.1f} s.")
    return path


# --------------------------------------------------------------------------------------
# The runs
# --------------------------------------------------------------------------------------


def _open(return_dict):
    """A run with its lazily opened images and what the report tells of its input."""
    from astroviper.distributed_applications.imaging.reports_generation.image_cube_single_field_report import (
        open_run,
    )

    names = (
        "image_store",
        "output_image_format",
        "image_data_variables_keep",
        "restoring_beam",
        "planes_without_fit",
        "parameters",
        "fft_backend",
        "processing_function_threads",
    )
    arguments = return_dict["report_arguments"]
    run = open_run(
        return_dict, **{name: arguments[name] for name in names if name in arguments}
    )
    run.read_input()
    return run


def _check_runs(runs, names):
    """Raise a ``ValueError`` if the images of the runs cannot be compared."""
    from astroviper.distributed_applications.reports.figure_style import (
        angle_unit,
        number_text,
    )

    def grid_of(images):
        """What must be the same: in words, as numbers, and their tolerance."""
        cell = images.cell_size
        unit, factor = angle_unit(cell, beam=True)
        size = f"{len(images.l)} \N{MULTIPLICATION SIGN} {len(images.m)} pixels"
        width = np.abs(np.diff(images.frequency)).min(initial=images.frequency[0])
        centre = [] if images.centre is None else images.centre[0]
        return [
            (frequency_range_text(images.frequency), images.frequency, 1e-3 * width),
            (
                f"{size} of {number_text(cell * factor, 6)} {unit}",
                np.concatenate([images.l, images.m]),
                1e-3 * cell,
            ),
            # The same numbers in two frames, such as ICRS and FK5, are taken for the same
            # place, as those of a known sky.
            (
                f"the centre {imaging_report.direction_text(images, [(0.0, 0.0)])[0]}",
                np.asarray(centre, dtype=np.float64),
                1e-3 * cell,
            ),
        ]

    first = runs[0].images
    for run, name in zip(runs, names, strict=True):
        images = run.images
        if images.axis != "frequency":
            raise ValueError(
                f"The run {name!r} made Taylor terms. Only cubes can be compared."
            )
        if images.restored not in images.images or images.beams is None:
            raise ValueError(
                f"The run {name!r} did not keep its restored image and its beam "
                "(sky_restored in image_data_variables_keep)."
            )
        different = [
            (planes_text(first.stokes), planes_text(images.stokes))
            for _ in range(first.stokes != images.stokes)
        ] + [
            (text, other_text if other_text != text else "others")
            for (text, value, tolerance), (other_text, other, _) in zip(
                grid_of(first), grid_of(images), strict=True
            )
            if value.shape != other.shape
            or not np.allclose(value, other, rtol=0.0, atol=tolerance)
        ]
        for text, other_text in different:
            raise ValueError(
                "The images of the runs must have the same pixels, channels and Stokes "
                f"planes. {names[0]!r} has {text}, {name!r} has {other_text}."
            )


class _CorrectedWhenRead(BackendArray):
    """The restored image of a run ``(time, frequency, polarization, l, m)``, which is
    corrected for the primary beam when it is read.

    One plane is made after the other, in the thread that reads the image: each needs the
    memory of several planes, and the threads of a dask pool would keep that for themselves.
    Q and U of a run that turned them to north after the restore are made together. The point
    sources that the sky model lists beside its pixels are corrected at their exact places.

    Parameters
    ----------
    run : RunReport
        With a primary beam. Without a model the restored image is divided by it.
    fft_options : dict
        The options of the FFTs.
    """

    def __init__(self, run, fft_options):
        from astroviper.processing_functions.imaging.imaging_conclude.polarization_to_north import (
            turn_linear_polarization,
        )

        images, img_xds = run.images, run.images.img_xds
        self._planes = [
            None if name not in img_xds else img_xds[name].transpose(..., "l", "m")
            for name in ("SKY_RESTORED", "PRIMARY_BEAM", "SKY_MODEL")
        ]
        beams = img_xds[images.beams].transpose(
            ..., "polarization", "beam_params_label"
        )
        self._beams = beams.values
        self._img_xds_with_list = img_xds if images.max_listed_sources else None
        self._limit, self._cell_size = images.primary_beam_limit, images.cell_size
        self._fft_options = fft_options
        # The planes that were restored relative to the axis m of the image.
        self._turned = []
        if run.turned_to_north and {"Q", "U"} <= set(images.stokes):
            self._turned = [images.stokes.index(label) for label in ("Q", "U")]
            self._turn = functools.partial(
                turn_linear_polarization,
                stokes=["Q", "U"],
                l=images.l,
                m=images.m,
                reference_direction=images.centre[0],
                processing_function_threads=fft_options["processing_function_threads"],
            )
        self.dims = self._planes[0].dims
        self.shape, self.dtype = self._planes[0].shape, self._planes[0].dtype

    def __getitem__(self, key):
        from xarray.core import indexing

        return indexing.explicit_indexing_adapter(
            key, self.shape, indexing.IndexingSupport.BASIC, self._corrected
        )

    def _corrected(self, key):
        """The part of the image at a whole number or a slice for each dimension."""
        *leading, rows, columns = key
        places = [
            np.arange(size)[part]
            for size, part in zip(self.shape, leading, strict=False)
        ]
        corrected, made = None, {}
        for number, place in enumerate(
            itertools.product(*(np.atleast_1d(numbers) for numbers in places))
        ):
            if place not in made:
                made |= self._corrected_planes(place)
            plane = made.pop(place)[rows, columns]
            if corrected is None:
                shape = [numbers.size for numbers in places if numbers.ndim]
                corrected = np.empty(
                    (np.prod(shape, dtype=int), *plane.shape), self.dtype
                )
            corrected[number] = plane
        return corrected.reshape(*shape, *plane.shape)

    def _corrected_planes(self, place):
        """``{place: plane}`` with the plane at a place, the numbers of its time, channel and
        polarization, and with those that are made together with it."""
        from astroviper.processing_functions.imaging.imaging_conclude.add_point_sources import (
            restored_point_sources,
        )
        from astroviper.processing_functions.imaging.imaging_conclude.primary_beam_correction import (
            correct_restored_image,
        )

        *channel, plane = place
        planes = self._turned if plane in self._turned else [plane]
        restored, primary_beam, model = (
            None if image is None else image[(*channel, planes)].values
            for image in self._planes
        )
        # A division alone does not mix the pixels.
        is_turned = len(planes) > 1 and model is not None
        if is_turned:
            restored, model = restored.copy(), model.copy()
            self._turn([restored, model], to_north=False)
        beam, sources = self._beams[(*channel, 0)], ()
        if self._img_xds_with_list is not None:
            sources = (
                (rows, columns, source[planes], level)
                for rows, columns, source, level in restored_point_sources(
                    self._img_xds_with_list, channel, beam, is_finished=not is_turned
                )
            )
        corrected = correct_restored_image(
            restored,
            primary_beam,
            self._limit,
            model,
            None if model is None else beam,
            self._cell_size,
            sources,
            **self._fft_options,
        )
        if is_turned:
            self._turn([corrected])
        return {
            (*channel, number): image
            for number, image in zip(planes, corrected, strict=True)
        }


def _on_the_sky(run, without_data, is_simulated, fft_options):
    """The images of a run with a restored one that is corrected for the primary beam, and a
    note if there is none or if it is not exact. The channels ``without_data`` have no noise.
    The data are those of a simulation if it ``is_simulated``.

    It is the one that the run kept, or else it is made from the others when it is read
    (:class:`_CorrectedWhenRead`)."""
    import xarray as xr
    from xarray.core import indexing

    images = run.images
    img_xds, note, noise = images.img_xds, "", images.noise
    if noise is not None:
        channels = xr.DataArray(np.arange(images.n_channels), dims="frequency")
        noise = noise.where(~channels.isin(without_data))

    def with_noise(img_xds):
        on_the_sky = RunImages(
            img_xds,
            primary_beam_limit=images.primary_beam_limit,
            **{**images.noise_options, "noise": noise},
        )
        on_the_sky.is_simulated = is_simulated
        return on_the_sky

    if images.corrected:
        return with_noise(img_xds), note
    if "PRIMARY_BEAM" not in img_xds:
        return with_noise(img_xds), (
            "The image is not corrected for the primary beam, which the run did not keep "
            "(primary_beam)."
        )
    if "SKY_MODEL" not in img_xds:
        note = (
            "The run did not keep its model (sky_model): its restored image is divided by "
            "the primary beam, which is not exact where this changes across the restoring "
            "beam."
        )
    corrected = _CorrectedWhenRead(run, fft_options)
    image = xr.Variable(corrected.dims, indexing.LazilyIndexedArray(corrected))
    return with_noise(img_xds.assign({_CORRECTED: image})), note


# --------------------------------------------------------------------------------------
# What the runs share
# --------------------------------------------------------------------------------------


class _Shared(NamedTuple):
    """What the comparisons of all runs have in common.

    ``same_data`` tells whether all runs read the same data, ``None`` if this is not known,
    and ``text_on_the_data`` what is different or not known, ``""`` for the same data.
    ``primary_beam_limit`` is the largest one of the runs, and ``pixels(channel)`` gives the
    pixels that all of them have (:class:`_SharedPixels`). ``noise`` holds for each run the
    noise by which its errors are divided, ``[n_channels, n_stokes]`` in Jy/beam before the
    correction for the primary beam; the runs of one of the ``groups``, lists of their
    numbers, have the same one. ``limits`` are the multiples of the noise that noise alone
    hardly passes, ``{plane: multiple}``."""

    same_data: bool | None
    text_on_the_data: str
    primary_beam_limit: float
    pixels: _SharedPixels
    noise: list
    groups: list
    limits: dict


class _SharedPixels:
    """The pixels at which all runs are compared: where each of them has a value in all
    planes, and a primary beam that is not below the ``limit``. An object is called with a
    channel, and gives them as ``[n_l, n_m]`` of bool. It is a class because what is found
    for one run is kept for the others, as bits.

    Parameters
    ----------
    runs : list of RunImages
        With the images that the runs kept.
    limit : float

    Attributes
    ----------
    runs_without_pixels : set of int
        The numbers of the runs that have no such pixel of their own in a channel that was
        asked for.
    """

    def __init__(self, runs, limit):
        self.limit = limit
        self.runs_without_pixels = set()
        self._images = [
            (images.images[images.restored], images.images.get("PRIMARY_BEAM"))
            for images in runs
        ]
        self._shape = (len(runs[0].l), len(runs[0].m))
        # {channel: bits}
        self._found = {}

    def __call__(self, channel):
        if channel not in self._found:
            self._found[channel] = np.packbits(self._find(channel))
        n_pixels = self._shape[0] * self._shape[1]
        bits = np.unpackbits(self._found[channel], count=n_pixels)
        return bits.reshape(self._shape).astype(bool)

    def _find(self, channel):
        def planes_of(image):
            image = image.isel(frequency=channel, missing_dims="ignore")
            return image.transpose("polarization", "l", "m")

        shared = np.ones(self._shape, dtype=bool)
        for number, (restored, primary_beam) in enumerate(self._images):
            of_run, restored = np.ones(self._shape, dtype=bool), planes_of(restored)
            for part in chunks_along(restored, "polarization"):
                of_run &= np.isfinite(restored[part].values).all(axis=0)
            if primary_beam is not None:
                level = planes_of(primary_beam)[0].values
                of_run &= level >= self.limit  # false for NaN
            if not of_run.any():
                self.runs_without_pixels.add(number)
            shared &= of_run
        return shared


def _what_is_shared(runs, names, on_the_sky, without_data):
    """The :class:`_Shared` of some runs.

    Parameters
    ----------
    runs : list of RunReport
    names : list of str
    on_the_sky : list of RunImages
        Their images as :func:`_on_the_sky` gives them.
    without_data : list of int
        The channels that are not compared.
    """
    first = on_the_sky[0]
    same_data, text = _compare_the_data(runs, names)
    noise = [images.noise_of_errors for images in on_the_sky]
    groups = [[number] for number in range(len(runs))]
    if same_data:
        groups = _groups_with_one_beam(on_the_sky)
        for group in groups:
            smallest = np.fmin.reduce([noise[number] for number in group])
            for number in group:
                noise[number] = smallest
    elif not first.is_simulated:
        # The differences from the first run hold the noise of both.
        noise = [np.hypot(noise[0], of_run) for of_run in noise]
    channels = [k for k in range(first.n_channels) if k not in without_data]
    channels = channels[:: -(-len(channels) // known_sky_report.MAX_COMPARED_CHANNELS)]
    limits = [images.limits_of_planes(channels) for images in on_the_sky]
    limit = max(
        [
            images.primary_beam_limit
            for images in on_the_sky
            if "PRIMARY_BEAM" in images.images
        ],
        default=0.0,
    )
    return _Shared(
        same_data,
        text,
        limit,
        _SharedPixels([run.images for run in runs], limit),
        noise,
        groups,
        {plane: max(of_run[plane] for of_run in limits) for plane in limits[0]},
    )


def _groups_with_one_beam(runs):
    """The numbers of the runs in groups with the same restoring beams, but for
    :data:`_SAME_BEAM`, each run in the first group with the beam of its first run."""
    groups = []
    for number, images in enumerate(runs):
        width = images.beams_of_channels[:, :2]
        for group in groups:
            ratio = width / runs[group[0]].beams_of_channels[:, :2]
            if np.nanmax(np.abs(np.log(ratio)), initial=0.0) <= _SAME_BEAM:
                group.append(number)
                break
        else:
            groups.append([number])
    return groups


def _compare_the_data(runs, names):
    """Whether some runs read the same data: the same processing set, data group and scans,
    and as far as it is known the same fields and the same number of visibilities.

    Returns
    -------
    is_same : bool or None
        ``None`` if a run did not record this.
    text : str
        What is different, or not known, in one sentence; ``""`` for the same data.
    """
    from astroviper.distributed_applications.reports.figure_style import count_text

    unknown = [
        repr(name)
        for name, run in zip(names, runs, strict=True)
        if not (run.parameters or {}).get("ps_store")
    ]
    if unknown:
        return None, (
            "It is not known whether the runs read the same data: "
            f"{and_text(unknown)} did not record it."
        )
    parameters = [run.parameters for run in runs]
    facts = {
        "processing set": _short_paths([of_run["ps_store"] for of_run in parameters]),
        "data group": [
            of_run.get("processing_set_data_group_name", "corrected")
            for of_run in parameters
        ],
        "scan intents": [str(of_run.get("scan_intents")) for of_run in parameters],
    }
    inputs = [run.run_input for run in runs]
    if None not in inputs:
        facts["fields"] = [and_text(run_input.fields) for run_input in inputs]
        facts["size"] = [
            count_text(run_input.n_samples, "visibilities") for run_input in inputs
        ]
    texts = [
        f"{what} "
        + ", ".join(
            f"{value} of {and_text([repr(names[number]) for number in numbers])}"
            for value, numbers in _groups_of(values)
        )
        for what, values in facts.items()
        if len(_groups_of(values)) > 1
    ]
    if not texts:
        return True, ""
    return False, f"The runs did not read the same data: {'; '.join(texts)}."


def _short_paths(paths):
    """Some paths without the folders that all of them have in common: different ones have
    different names."""
    paths = [os.path.normpath(str(path)) for path in paths]
    if len(set(paths)) == 1:
        return [file_name(path) for path in paths]
    parts = [path.split(os.sep) for path in paths]
    n_same = 0
    for of_all in zip(*parts, strict=False):
        if len(set(of_all)) > 1:
            break
        n_same += 1
    n_same = min(n_same, *(len(of_path) - 1 for of_path in parts))
    return ["/".join(of_path[n_same:]) for of_path in parts]


class _ErrorsOfARun(known_sky_report.KnownSkyComparison):
    """The channels of a run against the true sky, as one of several runs."""

    def _note_faint_channels(self, faint):
        """Nothing: the channels are chosen for all runs together."""


class _DifferencesFromARun(_ErrorsOfARun):
    """The channels of an image against those of another run, whose restored image takes the
    place of the true sky with the beam.

    Parameters
    ----------
    img_xds : xarray.Dataset
        As for :class:`~astroviper.distributed_applications.imaging.reports_generation.known_sky_report.KnownSkyComparison`,
        and so are the ``options``.
    reference : RunImages
        Of the other run.
    channel : int
        The channel of the first run included in every sample for the summary.
    """

    def __init__(self, img_xds, reference, channel, **options):
        self._reference, self._channel = reference, channel
        super().__init__(img_xds, None, **options)

    def _open_known_sky(self, img_xds):
        return True

    def _choose_images(self):
        names = [self.restored, "PRIMARY_BEAM", self.beams]
        self.images = self.images[[name for name in names if name in self.images]]
        return True

    def _channels_to_compare(self):
        # The first run has no difference from itself.
        if self._reference.img_xds is self.img_xds:
            return [self._channel]
        return super()._channels_to_compare()

    def _flux_of_the_known_sky(self, channels):
        # Always include the channel with the most model flux in the first run.
        return np.equal(channels, self._channel)

    def _note_flux_that_is_not_compared(self):
        """Nothing lies outside of an image with the same pixels."""

    def compare(self, channel, stokes=None):
        """The comparison of one channel, of all planes or of those in the list ``stokes``,
        from :func:`~astroviper.processing_functions.image_analysis.known_sky_comparison.compare_with_image`.

        Parameters
        ----------
        channel : int
        stokes : list of str, optional
        """
        restored, reference = (
            images.image_of(images.restored, channel)
            for images in (self, self._reference)
        )
        if stokes is not None:
            restored, reference = (
                image.sel(polarization=stokes) for image in (restored, reference)
            )
        return compare_with_image(
            restored, reference, pixels=self._compared_pixels(channel)
        )

    def why_not_compared(self, channel, part, brighter=None):
        """What the grey pixels of the figures are.

        Parameters
        ----------
        channel : int
        part : xarray.Dataset
        brighter : None
        """
        text = "Grey: not compared, because a run has no value there"
        if self.primary_beam_limit > 0:
            text += f" or a primary beam below {self.primary_beam_limit:g}"
        return f"{text}."


# --------------------------------------------------------------------------------------
# What the report shows, and what it keeps of a run
# --------------------------------------------------------------------------------------


class _Quantity(NamedTuple):
    """A row of the figures. ``name`` stands at its left; ``image`` is the variable of the
    comparison that it shows, or ``"SKY_RESIDUAL"``; ``labels`` holds its Stokes plane, or Q
    and U for the length of their vector."""

    name: str
    image: str
    labels: tuple


class _Sheet(NamedTuple):
    """Figures with a row for each of the ``quantities`` and a column for each of the
    ``runs`` (their numbers). ``name`` begins the names of the files, and ``title`` that of
    the figures."""

    name: str
    title: str
    quantities: list
    runs: list

    def figures(self):
        """The runs of each figure, about the same number in all."""
        n_figures = -(-len(self.runs) // MAX_RUNS_IN_A_FIGURE)
        return [part.tolist() for part in np.array_split(self.runs, n_figures)]

    def shape_with(self, run):
        """The number of the rows and of the columns of the figure with this run."""
        (columns,) = (part for part in self.figures() if run in part)
        return len(self.quantities), len(columns)


class _Layout(NamedTuple):
    """What the report shows of all runs; the first one chooses it.

    ``channel`` is that of the figures, and ``channel_text`` tells it in words. ``views``
    are the parts of the image
    (:class:`~astroviper.distributed_applications.imaging.reports_generation.known_sky_report.View`)
    with ``figures`` of the true sky, and ``sheets`` the figures of the runs for each of
    them. ``planes`` are those of the tables, and ``l`` and ``m`` the places of the pixels in
    radians. ``known_sky`` is the name of the true sky, ``""`` without one: ``first`` then
    holds the images of the first run, with which the others are compared."""

    channel: int
    channel_text: str
    views: list
    figures: list
    sheets: list
    planes: list
    l: np.ndarray
    m: np.ndarray
    known_sky: str
    first: RunImages | None

    @property
    def error_name(self):
        """What the report calls ``(image - reference) / peak``."""
        return "error" if self.known_sky else "difference"

    @property
    def symbol(self):
        """The same for the color bars."""
        return "F" if self.known_sky else "Difference"

    def tells_noise(self, shared):
        """Whether what is not above the noise is told as such. The noise of two images of the
        same data is nearly the same, and their difference can be smaller than it."""
        return bool(self.known_sky) or not shared.same_data


class _Image(NamedTuple):
    """An image of a run, as small as it is drawn: the entries ``panel`` of its panel, the
    ``end`` of its scale of colors, and its smallest ``noise``, NaN if it is not known."""

    panel: dict
    end: float
    noise: float


class _Part(NamedTuple):
    """A part of the image of a run: ``images``, ``{(name of the sheet, quantity):
    _Image}``, the ``errors`` of the ``planes`` of the :class:`_Layout` as
    :func:`_errors_of_planes` gives them, the ``peak`` in Jy/beam that they are parts of, and
    the sentence on the pixels that are not compared."""

    images: dict
    errors: dict
    peak: float
    not_compared: str


class _Run(NamedTuple):
    """What the report keeps of a run: texts, numbers and small images.

    ``rows`` are those of :meth:`RunReport.rows` for the channel of the figures, and
    ``comparison`` is the :class:`KnownSkyComparison` with the numbers of its channels, without
    images in memory. ``beam`` and ``beam_of_residual`` are those of the channel of the
    figures, and ``parts`` holds a :class:`_Part` for each view."""

    name: str
    rows: dict
    parameters: dict | None
    comparison: _ErrorsOfARun
    is_corrected: bool
    beam: np.ndarray
    beam_of_residual: np.ndarray
    parts: list
    notes: list


def _look_at(
    run,
    images,
    note,
    number,
    names,
    layout,
    known_sky_image,
    shared,
    with_residual,
    fft_options,
    reference_channel,
    figure_channel,
):
    """Read a run and compare it.

    Parameters
    ----------
    run : RunReport
    images : RunImages
    note : str
        Both from :func:`_on_the_sky`.
    number : int
        Of the run.
    names : list of str
        Of all runs.
    layout : _Layout or None
        ``None`` for the first run.
    known_sky_image : str or None
    shared : _Shared
    with_residual : list of int
        The runs that kept their residual.
    fft_options : dict
    reference_channel : int or None
        The channel with most model flux in the first run without a true sky.
    figure_channel : int or None
        The channel requested for the figures.

    Returns
    -------
    layout : _Layout
    run : _Run
    """
    options = {
        "primary_beam_limit": shared.primary_beam_limit,
        **images.noise_options,
        "noise_of_errors": shared.noise[number],
        "limits": shared.limits,
        "compared_pixels": shared.pixels,
        "with_model": False,
        "turned_to_north": run.turned_to_north,
        **fft_options,
    }
    if known_sky_image is not None:
        comparison = _ErrorsOfARun(images.img_xds, known_sky_image, **options)
    else:
        first = images if layout is None else layout.first
        comparison = _DifferencesFromARun(
            images.img_xds, first, reference_channel, **options
        )
    if comparison.statistics is None:
        # The first run has no pixel to compare if another one has none.
        blamed = min(shared.pixels.runs_without_pixels, default=number)
        raise ValueError(
            f"The run {names[blamed]!r} cannot be compared: {' '.join(comparison.notes)}"
        )
    if layout is not None:
        planes = comparison.compare(layout.channel)
    elif known_sky_image is not None:
        layout, planes = _layout_with_the_true_sky(
            comparison, len(names), figure_channel
        )
    else:
        channel = reference_channel if figure_channel is None else figure_channel
        planes = comparison.compare(channel)
        layout = _layout_with_the_first_run(
            images, channel, planes, names, with_residual
        )
    channel = layout.channel
    beam = comparison.beam(channel)
    of_residual = None
    if images.restored_noise is not None:
        of_residual = images.restored_noise.beam_of_residual(channel)
    if channel in comparison.statistics["channel"].values:
        is_bright = comparison.is_bright(channel)
    else:
        # A channel outside the sample still needs a brightness test for its figures.
        is_bright = bool(comparison._bright_in(comparison._numbers(channel, planes)))
    parts = [
        _part_of_run(
            number, comparison, images, planes, view, layout, shared, is_bright
        )
        for view in layout.views
    ]
    notes = [
        *filter(None, [note, _text_on_empty_channels(run.images)]),
        *comparison.notes,
        *known_sky_report.notes_on_the_noise(comparison),
    ]
    is_corrected = images.corrected
    # The results of the run need the memory of the comparison.
    comparison.release_planes()
    if images is not layout.first:
        images.release_planes()
    del planes
    # The numbers of all runs are those of one channel.
    run.channel = channel
    rows = run.rows()
    return layout, _Run(
        names[number],
        rows,
        run.parameters,
        comparison,
        is_corrected,
        beam,
        beam if of_residual is None else of_residual,
        parts,
        [*notes, *run.problems.values()],
    )


def _text_on_empty_channels(images):
    """A note on the channels in which a run has no data; ``""`` without any."""
    text = images.text_on_empty_channels
    if not text:
        return ""
    them = "it" if len(images.channels_without_data) == 1 else "them"
    return f"{text} The comparison leaves {them} out in all runs."


def _shown_planes(stokes):
    """The planes of the figures: the Stokes planes, but the linear polarization in the
    place of Q and U."""
    if not {"Q", "U"} <= set(stokes):
        return [(label,) for label in stokes]
    return [
        ("Q", "U") if label == "Q" else (label,) for label in stokes if label != "U"
    ]


def _plane_of(labels):
    """The name of a plane of the figures among the planes of the numbers."""
    return labels[0] if len(labels) == 1 else LINEAR_POLARIZATION


def _name_of(plane):
    """The name of a plane of the numbers in words."""
    return plane if plane == LINEAR_POLARIZATION else plane_name(plane)


def _layout_with_the_true_sky(comparison, n_runs, figure_channel):
    """The :class:`_Layout` of a report with the true sky, from the ``comparison`` of the
    first run, and the comparison of the channel of the figures."""
    channel = comparison.brightest if figure_channel is None else figure_channel
    planes, views, compact = known_sky_report.compare_channel(comparison, channel)
    # The other runs have their largest errors at other places. The errors about the
    # brightest source reach far in a run without a correction.
    width = comparison.beam_width(channel) / comparison.cell_size
    reach = 0.5 * known_sky_report.BEAMS_IN_ZOOM * width
    views = [
        view._replace(
            region=known_sky_report.region_around(comparison, view.place, reach)
        )
        if view.is_source
        else view
        for view in views
        if view.name != "_largest_error"
    ]
    figures = [
        _draw_the_true_sky(comparison, planes, channel, view, views, compact)
        for view in views
    ]
    first = comparison.stokes[comparison.first_plane]
    quantities = [
        _Quantity(f"Restored image, {plane_name(first)}", "RESTORED", (first,)),
        *(
            _Quantity(f"F of {_with_article(_plane_of(labels))}", "ERROR", labels)
            for labels in _shown_planes(comparison.stokes)
        ),
    ]
    sheet = _Sheet(
        "runs", "The runs against the true sky", quantities, list(range(n_runs))
    )
    return _Layout(
        channel,
        comparison.channel_text(channel),
        views,
        figures,
        [sheet],
        comparison.statistics["polarization"].values.tolist(),
        comparison.l,
        comparison.m,
        file_name(comparison.known_sky_image),
        None,
    ), planes


def _with_article(plane):
    """The name of a plane, to follow "of"."""
    return f"the {plane}" if plane == LINEAR_POLARIZATION else _name_of(plane)


def _layout_with_the_first_run(images, channel, planes, names, with_residual):
    """The :class:`_Layout` of a report without a true sky, from the images of the first
    run and the comparison ``planes`` of the ``channel`` of the figures with itself."""
    whole = {"l": slice(0, len(images.l)), "m": slice(0, len(images.m))}
    views = [known_sky_report.View("", "The whole image", whole)]
    region = imaging_report.emission_region(images, channel)
    if region is not None:
        views.append(
            known_sky_report.View("_emission", "The brightest emission", region)
        )
    width = images.beam_width(channel) / images.cell_size
    longest = max(axis.stop - axis.start for axis in views[-1].region.values())
    if longest > known_sky_report.MAX_BEAMS_IN_IMAGE * width:
        place = _brightest_pixel(planes, images.stokes[images.first_plane])
        no_sources = np.zeros((0, 2), dtype=int)
        views.append(
            known_sky_report.brightest_source(images, place, no_sources, width)
        )
    shown = _shown_planes(images.stokes)

    def rows(image, planes):
        return [
            _Quantity(sentence(_name_of(_plane_of(labels))), image, labels)
            for labels in planes
        ]

    runs = list(range(len(names)))
    sheets = [
        _Sheet("restored", "The restored images", rows("RESTORED", shown), runs),
        _Sheet(
            "differences",
            f"The differences from {names[0]!r}",
            rows("ERROR", shown),
            runs[1:],
        ),
    ]
    if with_residual:
        planes = [(label,) for label in images.stokes]
        sheets.append(
            _Sheet(
                "residuals",
                "The residuals",
                rows("SKY_RESIDUAL", planes),
                with_residual,
            )
        )
    linear = [LINEAR_POLARIZATION] if {"Q", "U"} <= set(images.stokes) else []
    return _Layout(
        channel,
        images.channel_text(channel),
        views,
        [],
        sheets,
        [*images.stokes, *linear],
        images.l,
        images.m,
        "",
        images,
    )


def _errors_of_planes(largest, rms, noise):
    """The errors of some planes for the tables and the figures: the ``largest`` ones
    (:class:`LargestError`), their ``rms`` and that of the ``noise``, parts of the peak.

    Returns
    -------
    dict
        ``{name: numbers of the planes}``: ``"largest"``, ``"times_noise"``, ``"rms"`` and
        ``"noise"``, and whether the largest one can be a peak of the noise
        (``"is_noise"``).
    """
    return {
        "largest": np.array([error.part for error in largest]),
        "times_noise": np.array([error.times_noise for error in largest]),
        "is_noise": np.array([error.is_noise for error in largest]),
        "rms": np.asarray(rms),
        "noise": np.asarray(noise),
    }


def _errors_over_the_channels(layout, runs, shared):
    """The errors of the runs over the same channels.

    These are the channels in which the true sky is bright enough in every run. If there is
    none, they are those of the run with the most noise, or all.

    Parameters
    ----------
    layout : _Layout
    runs : list of _Run
        Those that are compared.
    shared : _Shared

    Returns
    -------
    errors : list of dict
        Of each run, as :func:`_errors_of_planes` gives them.
    where : str
        Which channels these are, to follow a noun.
    """
    comparisons = [run.comparison for run in runs]
    channels = [
        comparison.statistics["channel"].values.tolist() for comparison in comparisons
    ]
    channels = [k for k in channels[0] if all(k in others for others in channels)]
    if not channels:
        raise ValueError("The runs have no channel in common that can be compared.")
    bright = np.array(
        [[comparison.is_bright(k) for k in channels] for comparison in comparisons]
    )
    chosen = bright.all(axis=0)
    if not chosen.any():
        noise = [np.nanmean(comparison.noise_of_errors) for comparison in comparisons]
        chosen = bright[int(np.nanargmax(noise))]
    errors = [
        known_sky_report.errors_over_channels(
            comparison.statistics.sel(polarization=layout.planes).isel(
                frequency=[comparison._index_of(channel) for channel in channels]
            ),
            shared.limits,
            chosen,
        )
        for comparison in comparisons
    ]
    where = known_sky_report.where_text(comparisons[0], chosen)
    return [
        _errors_of_planes(of_run.largest, of_run.rms, of_run.noise) for of_run in errors
    ], where or " in all channels" * (comparisons[0].n_channels > 1)


def _part_of_run(number, comparison, images, planes, view, layout, shared, is_bright):
    """The :class:`_Part` of a view.

    Parameters
    ----------
    number : int
        Of the run.
    comparison : KnownSkyComparison
        With the true sky or with the first run.
    images : RunImages
        Of the run.
    planes : xarray.Dataset
        The comparison of the channel of the figures.
    view : View
    layout : _Layout
    shared : _Shared
    is_bright : bool
        Whether the reference sky is bright enough in this channel.
    """
    from astroviper.distributed_applications.reports.figure_style import rows_of

    channel, region = layout.channel, view.region
    part = comparison_of_region(planes, region)
    peak = float(part["PEAK"])

    def noise_there(labels, of=comparison):
        noise = of.noise_of(channel, labels)
        return noise.isel(region) if np.ndim(noise) else noise

    numbers = known_sky_error_statistics(part, noise_there, shared.limits)
    errors = known_sky_report.largest_errors(numbers, channel, shared.limits, is_bright)
    plates = known_sky_report.plates_of(
        errors, layout.error_name, tells_noise=layout.tells_noise(shared)
    )
    reach = int(np.ceil(images.beam_width(channel) / images.cell_size))
    near = [
        slice(max(0, at - axis.start - reach), at - axis.start + reach + 1)
        for at, axis in zip(view.place, region.values(), strict=True)
    ]

    def largest_near(plane):
        """The largest value within a beam of the place that a view is about: it is inside
        the scale of colors, also where the noise is larger than elsewhere."""
        if not any(view.place):
            return 0.0
        values = rows_of(plane, near[0])[:, near[1]]
        return np.nan_to_num(np.abs(values)).max(initial=0.0)

    relative_noise = comparison.relative_noise(channel)
    if relative_noise is not None:
        relative_noise = relative_noise.isel(region).values
    places = [part[axis].values for axis in ("l", "m")]
    first = part["polarization"].values.tolist()[comparison.first_plane]
    brightest = [
        axis[pixel]
        for axis, pixel in zip(places, _brightest_pixel(part, first), strict=True)
    ]
    found = {}
    for sheet in layout.sheets:
        for quantity in sheet.quantities if number in sheet.runs else ():
            labels, more, at_least = list(quantity.labels), {}, 0.0
            if quantity.image == "SKY_RESIDUAL":
                plane = images.image_of("SKY_RESIDUAL", channel).isel(region)
                plane = plane.sel(polarization=labels[0]).transpose("l", "m").values
                # It is the same at all places.
                noise, of_place = images.noise_of_residual(channel, labels), None
            else:
                plane = known_sky_report.compared_plane(part, quantity.image, labels)
                of_errors = quantity.image == "ERROR"
                noise = noise_there(labels, comparison if of_errors else images)
                of_place = relative_noise
            if images.is_without_noise or not np.isfinite(noise).any():
                more = images.noise_of_colors(channel, labels) | {"has_noise": False}
                left = more.pop("noise")
                noise = np.nan if left is None else left
            if quantity.image == "RESTORED" and labels == [first]:
                more |= images.rings(channel)
                at_least = peak
            if quantity.image == "ERROR":
                noise = noise / peak
                note, place = plates[_plane_of(labels)]
                more |= {"note": note, "free_places": [brightest]}
                if place is not None:
                    more |= {"circles": [place], "circle_size": 6.0}
                    at_least = np.nan_to_num(errors[_plane_of(labels)].part)
            at_least = max(at_least, largest_near(plane))
            found[sheet.name, quantity] = _small_image(
                plane,
                noise,
                of_place,
                places,
                sheet.shape_with(number),
                comparison.beam(channel),
                more,
                at_least,
            )
    numbers = numbers.sel(polarization=layout.planes)
    return _Part(
        found,
        _errors_of_planes(
            [errors[plane] for plane in layout.planes],
            numbers["RMS_ERROR"].values,
            numbers["NOISE"].values / peak,
        ),
        peak,
        comparison.why_not_compared(channel, part),
    )


def _brightest_pixel(part, stokes):
    """The pixel ``(l, m)`` where the known sky with the beam of a comparison is the
    brightest in a plane."""
    known_sky = part["KNOWN_SKY"].sel(polarization=stokes).transpose("l", "m").values
    compared = part["COMPARED"].transpose("l", "m").values
    # Some rows at a time, without a copy of the plane.
    largest = [
        np.abs(row).max(where=is_compared, initial=0.0)
        for row, is_compared in zip(known_sky, compared, strict=True)
    ]
    row = int(np.argmax(largest))
    return row, int(np.argmax(np.where(compared[row], np.abs(known_sky[row]), -1.0)))


def _small_image(plane, noise, relative_noise, places, shape, beam, more, at_least):
    """An :class:`_Image`.

    Parameters
    ----------
    plane : numpy.ndarray, [n_l, n_m], or CalculatedPlane
    noise : float or array_like
        In the unit of the plane.
    relative_noise : numpy.ndarray, [n_l, n_m], or None
    places : list of numpy.ndarray
        ``l`` and ``m`` of the pixels in radians.
    shape : tuple of int
        The number of the rows and columns of the figure.
    beam : array_like, [3]
        In radians.
    more : dict
        Other entries of the panel.
    at_least : float
        The scale of colors holds this value: the largest one, where the noise is larger
        than elsewhere.
    """
    from astroviper.distributed_applications.reports.report_plots import (
        end_of_scale,
        small_plane,
    )

    panel = small_plane(plane, *places, *shape, beam)
    if relative_noise is not None:
        small = small_plane(relative_noise, *places, *shape, beam)
        panel["relative_noise"] = small["plane"]
    smallest = known_sky_report.smallest_value(noise)
    return _Image(
        {**panel, **more},
        max(end_of_scale(plane, relative_noise), float(at_least)),
        np.nan if smallest is None else smallest,
    )


# --------------------------------------------------------------------------------------
# The figures
# --------------------------------------------------------------------------------------


def _draw_the_true_sky(comparison, planes, channel, view, views, compact):
    """The figure of the true sky with the beam in a view: the total intensity, the linear
    polarization with the direction of the electric field, and Stokes V if it is not 0.

    Parameters
    ----------
    comparison : KnownSkyComparison
        Of the first run.
    planes : xarray.Dataset
        The comparison of the ``channel``.
    channel : int
    view : View
    views : list of View
        All of them: the first one shows the places of the others.
    compact : numpy.ndarray of int, [n_source, 2]
        The pixels of the brightest compact sources.
    """
    from astroviper.distributed_applications.reports.report_plots import (
        end_of_scale,
        plot_sky_images,
    )

    part = planes.isel(view.region)

    def noise_there(labels):
        noise = comparison.noise_of(channel, labels)
        return noise.isel(view.region).values if np.ndim(noise) else noise

    marks, texts = {}, []
    if view is views[0]:
        texts, marks = known_sky_report.circles_of_views(
            comparison, channel, views, compact
        )
    field, panels = None, []
    if {"Q", "U"} <= set(comparison.stokes):
        field = comparison.field_and_depth(
            channel,
            [
                known_sky_report.compared_plane(part, "KNOWN_SKY", [label])
                for label in ("Q", "U")
            ],
            view.region,
        )
    for labels in _shown_planes(comparison.stokes):
        name = sentence(_name_of(_plane_of(labels)))
        plane = known_sky_report.compared_plane(part, "KNOWN_SKY", list(labels))
        if panels and not end_of_scale(plane) > _ROUNDING * float(planes["PEAK"]):
            texts.append(f"{name} of the true sky is 0 in this image.")
            continue
        has_field = labels == ("I",) or len(labels) == 2
        panels.append(
            {
                "plane": plane,
                "title": "Total intensity (Stokes I)" if labels == ("I",) else name,
                "signed": len(labels) == 1 and labels != ("I",),
                "stretch": "asinh",
                "noise": known_sky_report.smallest_value(noise_there(list(labels)))
                or comparison.noise_of_colors(channel, list(labels))["noise"],
                "has_noise": False,
                "noise_name": comparison.name_of_depth(channel),
                "electric_field": field if has_field else None,
                **({} if panels else marks),
            }
        )
    return plot_sky_images(
        panels,
        part["l"].values,
        part["m"].values,
        f"The true sky: {known_sky_report.with_small_letter(view.title)}",
        f"{sentence(comparison.channel_text(channel))}. {comparison.known_sky_text}",
        " ".join(texts) or None,
        comparison.beam(channel),
        max_columns=3,
        blank=comparison.why_not_compared(channel, part),
    )


def _draw_runs(sheet, runs, columns, view, layout, shared, title):
    """A figure of a :class:`_Sheet`.

    Parameters
    ----------
    sheet : _Sheet
    runs : list of _Run
        All runs: their images have one scale of colors.
    columns : list of int
        The runs of this figure.
    view : int
        The number of the view.
    layout : _Layout
    shared : _Shared
    title : str
    """
    from astroviper.distributed_applications.reports.figure_style import (
        beam_text,
        part_unit,
        sky_frame,
    )
    from astroviper.distributed_applications.reports.report_plots import (
        plot_image_rows,
        plot_sky_images,
    )

    shown = [runs[number] for number in columns]
    is_residual = sheet.name == "residuals"
    beams = [run.beam_of_residual if is_residual else run.beam for run in shown]
    beam_name = "beam of the residual" if is_residual else "restoring beam"
    with_beam = {}
    for run, beam in zip(shown, beams, strict=True):
        with_beam.setdefault(beam_text(beam), []).append(repr(run.name))
    region = layout.views[view].region
    l, m = layout.l[region["l"]], layout.m[region["m"]]  # noqa: E741
    rows = []
    for quantity in sheet.quantities:
        # All residuals have one scale, as in the report of one run.
        of_scale = [
            runs[number].parts[view].images[sheet.name, other]
            for other in (sheet.quantities if is_residual else [quantity])
            for number in sheet.runs
        ]
        limit = max(image.end for image in of_scale)
        noises = [image.noise for image in of_scale if image.noise > 0]
        factor, unit, name = 1.0, "Jy/beam", "Brightness"
        if quantity.image == "ERROR":
            factor, unit = part_unit(limit)
            name = layout.symbol
        is_plane = len(quantity.labels) == 1
        panels = [
            {
                **panel,
                "plane": factor * panel["plane"],
                "quantity": name,
                "unit": unit,
                "signed": is_plane
                and (quantity.image != "RESTORED" or quantity.labels[0] in "QUV"),
                "stretch": "asinh",
                "limit": factor * limit,
                "noise": factor * min(noises) if noises else None,
            }
            for panel in (
                run.parts[view].images[sheet.name, quantity].panel for run in shown
            )
        ]
        for panel, beam in zip(panels, beams, strict=True):
            if beam_text(beam) != beam_text(beams[0]):
                names = and_text(with_beam[beam_text(beam)])
                panel |= {"beam": beam, "beam_name": f"that of {names}"}
        rows.append({"name": quantity.name, "l": l, "m": m, "panels": panels})
    subtitle, explanation = _texts_of_figure(sheet, shown, view, layout, shared)
    not_compared = max((run.parts[view].not_compared for run in shown), key=len)
    if len(with_beam) > 1:
        beam_name += f" of {and_text(with_beam[beam_text(beams[0])])}"
    if len(shown) == 1:
        # The images beside each other need less room than above each other. They are
        # small: what would stand on them stands above them.
        titles = [
            "\n".join(filter(None, [row["name"], row["panels"][0].pop("note", None)]))
            for row in rows
        ]
        return plot_sky_images(
            [
                {**row["panels"][0], "title": text}
                for row, text in zip(rows, titles, strict=True)
            ],
            l,
            m,
            title,
            subtitle,
            explanation,
            beams[0],
            beam_name,
            max_columns=2 if len(rows) == 4 else 3,
            blank=not_compared,
            whole_frame=sky_frame(layout.l, layout.m),
        )
    return plot_image_rows(
        rows,
        title,
        subtitle,
        explanation,
        beams[0],
        [run.name for run in shown],
        not_compared,
        one_bar=True,
        beam_name=beam_name,
        whole_frame=sky_frame(layout.l, layout.m),
    )


def _texts_of_figure(sheet, runs, view, layout, shared):
    """The subtitle and the explanation of a figure with some runs."""
    subtitle = f"{sentence(layout.channel_text)}."
    is_residual = sheet.name == "residuals"
    images = "All images" if is_residual else "All images of a row"
    others = ", also those of the other figures," if len(sheet.figures()) > 1 else ""
    text_on_the_scale = f"{images}{others} have one scale."
    if len(sheet.runs) == 1 and not is_residual:
        text_on_the_scale = "Each image has its own scale."
    if is_residual:
        text = "The residuals are not corrected for the primary beam."
        explanation = f"{text_on_the_scale} {_text_on_the_noise(sheet, runs, view)}"
        return f"{subtitle} {text}", explanation.rstrip()
    subtitle = f"{subtitle} {_text_on_the_correction(runs)}"
    texts = []
    if any(quantity.image == "ERROR" for quantity in sheet.quantities):
        texts += [
            _definition(layout),
            _text_on_the_peak(layout, [run.parts[view].peak for run in runs]),
        ]
        has_noise = _has_noise(shared)
        if any(len(quantity.labels) == 2 for quantity in sheet.quantities):
            texts.append(_TEXT_ON_LINEAR_POLARIZATION)
            texts.append(TEXT_ON_THE_NOISE_OF_A_LENGTH * has_noise)
        circle = f"Circle: the largest {layout.error_name}"
        if has_noise:
            circle += " that is no peak of the noise"
            if not layout.tells_noise(shared):
                circle += ", or without one the largest multiple of the noise"
        texts += [f"{circle}.", text_on_the_scale]
    else:
        texts += [text_on_the_scale, _text_on_the_noise(sheet, runs, view)]
    return subtitle, " ".join(filter(None, texts))


def _text_on_the_noise(sheet, runs, view):
    """The noise of the images of a figure that has no errors as multiples of it; ``""`` if
    it is not known."""
    from astroviper.distributed_applications.reports.figure_style import (
        brightness_unit,
        number_text,
    )

    noises = [
        run.parts[view].images[sheet.name, quantity].noise
        for run in runs
        for quantity in sheet.quantities
    ]
    noises = [noise for noise in noises if noise > 0]
    if not noises:
        return ""
    factor, unit = brightness_unit(max(noises))
    # Once, if the numbers are the same.
    ends = [number_text(factor * end(noises), 3) for end in (min, max)]
    text = f"The noise of a Stokes plane is {' to '.join(dict.fromkeys(ends))} {unit}"
    if sheet.name != "residuals" and any(run.is_corrected for run in runs):
        text += ", where it is smallest"
    text += "."
    if any(len(quantity.labels) == 2 for quantity in sheet.quantities):
        text += f" {TEXT_ON_THE_NOISE_OF_A_LENGTH}"
    return text


def _text_on_the_correction(runs):
    """Whether the restored images are corrected for the primary beam."""
    not_corrected = [repr(run.name) for run in runs if not run.is_corrected]
    if len(not_corrected) == len(runs):
        return "The restored images are not corrected for the primary beam."
    exception = f", but not that of {and_text(not_corrected)}" if not_corrected else ""
    return (
        f"Each restored image is corrected for the primary beam of its run{exception}."
    )


def _has_noise(shared):
    """Whether the noise of a run is known."""
    return any(np.isfinite(of_run).any() for of_run in shared.noise)


def _text_on_the_choice(layout, shared):
    """Which error is called the largest one; ``""`` if this is clear without a noise."""
    if not _has_noise(shared):
        return ""
    of_stokes = times_noise_text(shared.limits[layout.planes[0]])
    of_length = shared.limits.get(LINEAR_POLARIZATION)
    if of_length is not None and times_noise_text(of_length) != of_stokes:
        of_length = times_noise_text(of_length)
        of_stokes += f" at their place, for the linear polarization {of_length},"
    else:
        of_stokes += " at their place,"
    text = (
        f"The largest {layout.error_name} is sought among those above {of_stokes} which "
        "noise alone hardly reaches"
    )
    if not layout.tells_noise(shared):
        text += (
            "; if there is none, it is the one with the largest multiple of the noise"
        )
    return f"{text}."


def _text_on_the_pixels(shared, where):
    """Which pixels of the images are compared, to follow "of". Which channels these are is
    told by ``where``. Each has its own pixels, those with its primary beam."""
    text = f"all pixels{where} that every run has"
    if shared.primary_beam_limit > 0:
        text += f", with a primary beam of at least {shared.primary_beam_limit:g}"
    return text


def _text_on_the_shared_noise(shared, runs):
    """Which runs have one noise, and why; ``""`` if none is known."""
    if all(run.comparison.is_without_noise for run in runs):
        return known_sky_report.text_on_the_chosen_noise(runs[0].comparison)
    if not _has_noise(shared):
        return ""
    groups = [group for group in shared.groups if len(group) > 1]
    why = (
        "the smallest one of theirs, because their restoring beams agree within "
        f"{100 * _SAME_BEAM:g} %"
    )
    if len(shared.groups) == 1:
        return f"All runs have one noise, {why}."
    if not groups:
        why = "restoring beams are different" if shared.same_data else "data can differ"
        return f"Each run has its own noise: their {why}."
    texts = [
        f"{and_text([repr(runs[number].name) for number in group])} have one noise, {why}"
        for group in groups
    ]
    others = (
        "" if sum(map(len, groups)) == len(runs) else "; each other run has its own"
    )
    return f"{'; '.join(texts)}{others}."


def _definition(layout):
    """What the errors, or the differences, are."""
    if layout.known_sky:
        return "F = (restored image \N{MINUS SIGN} true sky with the beam) / peak."
    return "Difference = (restored image \N{MINUS SIGN} that of the first run) / peak."


def _text_on_the_peak(layout, peaks):
    """What the peak is, and its value in Jy/beam if this is the same for all runs."""
    from astroviper.distributed_applications.reports.figure_style import brightness_text

    of_image = (
        "true sky with the beam" if layout.known_sky else "image of the first run"
    )
    planes = "Stokes\N{NO-BREAK SPACE}I" if "I" in layout.planes else "all planes"
    texts = {brightness_text(peak) for peak in peaks}
    value = f", {texts.pop()}" if len(texts) == 1 else ""
    return (
        f"The peak is the largest value of the {of_image} in {planes} in this part of the "
        f"image{value}."
    )


# --------------------------------------------------------------------------------------
# The sections
# --------------------------------------------------------------------------------------


def _add_summary(document, layout, runs, shared):
    """The errors of the runs in words, in a figure and in a table.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    layout : _Layout
    runs : list of _Run
    shared : _Shared
    """
    from astroviper.distributed_applications.reports.figure_style import beam_text
    from astroviper.distributed_applications.reports.report_plots import (
        plot_errors_of_runs,
    )

    document.section("Summary")
    name, compared = layout.error_name, _compared_runs(layout, runs)
    n_runs = f"{len(runs)} runs"
    if shared.same_data:
        n_runs += " of the same data"
    elif shared.same_data is False:
        n_runs += " of different data"
        document.problem(
            f"{shared.text_on_the_data} Their images are different for this reason, too."
        )
    texts = [
        f"{n_runs}, compared with the true sky {layout.known_sky}."
        if layout.known_sky
        else f"{n_runs}. Their restored images are compared with that of the first run, "
        f"{runs[0].name!r}."
    ]
    if shared.same_data is None:
        texts.append(shared.text_on_the_data)
    texts.append(_text_on_the_correction(runs))
    if not layout.known_sky and len({beam_text(run.beam) for run in runs}) > 1:
        texts.append(
            "The runs have different restoring beams. The same sky then has another "
            "brightness per beam, which is a part of the differences."
        )
    choice = _text_on_the_choice(layout, shared)
    texts += [_definition(layout), choice]
    document.text(" ".join(filter(None, texts)))
    errors, where = _errors_over_the_channels(layout, compared, shared)
    stokes = [plane for plane in layout.planes if plane != LINEAR_POLARIZATION]
    planes = [_plane_of(labels) for labels in _shown_planes(stokes)]
    rows = [layout.planes.index(plane) for plane in planes]
    largest, rms, noise, in_noise = (
        np.array([of_run[key][rows] for of_run in errors])
        for key in ("largest", "rms", "noise", "is_noise")
    )
    in_noise &= layout.tells_noise(shared) & (largest > 0)
    explanation = [_definition(layout)]
    if LINEAR_POLARIZATION in layout.planes:
        explanation.append(_TEXT_ON_LINEAR_POLARIZATION)
        explanation.append(TEXT_ON_THE_NOISE_OF_A_LENGTH * _has_noise(shared))
    explanation.append(choice)
    if in_noise.any():
        explanation.append(f"In the noise: no {name} is above this limit.")
    names = [run.name for run in compared]
    texts = [
        f"{_name_of(plane)} "
        + _text_on_the_largest(
            [repr(run) for run in names], name, shared.limits[plane], *of_plane
        )
        for plane, *of_plane in zip(planes, largest.T, in_noise.T, strict=True)
        if np.isfinite(of_plane[0]).all()
    ]
    pixels = _text_on_the_pixels(shared, where)
    if texts:
        document.text(f"Largest {name}s as parts of the peak: {'; '.join(texts)}.")
        document.figure(
            plot_errors_of_runs(
                names,
                [sentence(_name_of(plane)) for plane in planes],
                largest,
                rms,
                noise,
                "The errors of the runs against the true sky"
                if layout.known_sky
                else f"The differences from {runs[0].name!r}",
                f"{sentence(pixels)}.",
                " ".join(filter(None, explanation)),
                layout.symbol,
                in_noise,
            ),
            "errors_of_the_runs",
        )
    _add_errors(
        document,
        layout,
        compared,
        errors,
        f"Of {pixels}. {_text_on_the_shared_noise(shared, runs)}".rstrip(),
    )


def _text_on_the_largest(names, error_name, limit, largest, in_noise):
    """The errors of a plane, from the smallest to the largest, with the ``names`` of the
    runs. Those ``in_noise`` can be peaks of the noise: they have a sentence with the
    ``limit`` in the place of a number."""
    from astroviper.distributed_applications.reports.figure_style import part_text

    def of_runs(numbers):
        if len(numbers) == len(names) > 1:
            return "(all runs)"
        return f"({and_text([names[number] for number in numbers])})"

    if not largest.any():
        return f"no {error_name}"
    order = [int(number) for number in np.argsort(largest) if not in_noise[number]]
    texts = []
    if order:
        low, high = (part_text(largest[order[end]]) for end in (0, -1))
        if low == high:
            texts.append(f"{high} {of_runs(order)}")
        else:
            texts.append(f"{low} {of_runs(order[:1])} to {high} {of_runs(order[-1:])}")
    if len(order) < len(names):
        no_error = known_sky_report.no_error_text(limit, error_name)
        texts.append(f"{no_error} {of_runs(np.flatnonzero(in_noise))}")
    return ", ".join(texts)


def _compared_runs(layout, runs):
    """The runs that have errors: the first one is no run to compare with itself."""
    return runs if layout.known_sky else runs[1:]


def _add_errors(document, layout, runs, errors, caption):
    """A table of the errors, with a group of rows for each quantity."""
    import pandas as pd

    from astroviper.distributed_applications.reports.figure_style import part_unit

    rows = []
    rms = f"rms of {'F' if layout.known_sky else 'the difference'}"
    for quantity, key in (
        (f"largest {layout.error_name}", "largest"),
        (f"largest {layout.error_name} / noise", "times_noise"),
        (rms, "rms"),
        (f"{rms} from the noise", "noise"),
    ):
        values = np.array([of_run[key] for of_run in errors], dtype=np.float64)
        if not np.isfinite(values).any():
            continue
        if key != "times_noise":
            factor, unit = part_unit(np.nanmax(values))
            quantity, values = f"{quantity} ({unit})", factor * values
        rows += [
            ("" if number else quantity, run.name, *of_run)
            for number, (run, of_run) in enumerate(zip(runs, values, strict=True))
        ]
    columns = ["", "run", *map(_name_of, layout.planes)]
    document.table(
        pd.DataFrame(rows, columns=columns).set_index(["", "run"]),
        caption=caption,
        float_format="{:.3g}",
    )


def _add_images(document, layout, runs, shared):
    """The figures of each view, and their numbers in folds.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    layout : _Layout
    runs : list of _Run
    shared : _Shared
    """
    document.section("The images")
    for number, view in enumerate(layout.views):
        if len(layout.views) > 1:
            document.subsection(view.title)
        what = known_sky_report.with_small_letter(view.title)
        if layout.figures:
            document.figure(layout.figures[number], f"true_sky{view.name}")
        for sheet in layout.sheets:
            figures = sheet.figures()
            for index, columns in enumerate(figures, start=1):
                title, name = f"{sheet.title}: {what}", f"{sheet.name}{view.name}"
                if len(figures) > 1:
                    title += f" ({index} of {len(figures)})"
                    name += f"_{index}"
                document.figure(
                    _draw_runs(sheet, runs, columns, number, layout, shared, title),
                    name,
                )
        compared = _compared_runs(layout, runs)
        with document.fold("The numbers of these images", in_pdf=True):
            _add_errors(
                document,
                layout,
                compared,
                [run.parts[number].errors for run in compared],
                f"Of all compared pixels of {what}, {layout.channel_text}. "
                + _text_on_the_peak(
                    layout, [run.parts[number].peak for run in compared]
                ),
            )


def _add_differences(document, runs, shared):
    """What the runs did in another way, and what was the same.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    runs : list of _Run
    shared : _Shared
    """
    from astroviper.distributed_applications.reports.report import add_full_paths

    document.section("What is different between the runs")
    asked = _entries(runs, ("Corrections", "How", "What"))
    different, others = [], []
    for quantity, texts in asked:
        if len(texts) > 1:
            is_known = [text != _NOT_KNOWN for text, _ in texts]
            (different if sum(is_known) > 1 else others).append((quantity, texts))
    recorded = {run.name: run.parameters for run in runs if run.parameters is not None}
    parameters, paths = [], []
    for name, values in _different_parameters(recorded):
        of_runs = [values.get(run.name, _NOT_RECORDED) for run in runs]
        parameters.append((name, _values_in_words(_groups_of(of_runs), paths)))
    if different:
        _add_entries(document, runs, different)
    else:
        is_same = {name for name, _ in parameters} <= _OF_THE_OUTPUT
        what = "the same corrections and the same method"
        if shared.same_data:
            what = "the same corrections, the same method and the same data"
        document.text(
            f"The runs recorded {what}"
            + ("." if is_same else ", but not the same parameters: see below.")
        )
    document.text(method_report.NOT_CORRECTED)
    # With what only some of the runs recorded.
    came_out = _entries(runs, ("Result", "Work")) + others
    with document.fold("The results and the work of the runs", in_pdf=True):
        _add_entries(document, runs, came_out)
    same = [entry for entry in asked if len(entry[1]) == 1]
    if same:
        with document.fold("What is the same in all runs"):
            _add_entries(document, runs, same)
    if parameters:
        with document.fold("The parameters that are different"):
            _add_entries(document, runs, parameters)
        add_full_paths(document, paths)
    notes = {}
    for run in runs:
        for note in run.notes:
            notes.setdefault(note, []).append(run.name)
    for note, names in notes.items():
        whose = "All runs"
        if len(names) < len(runs):
            whose = and_text([repr(name) for name in names])
        document.note(f"{whose}: {note}")


def _entries(runs, groups):
    """The rows of some groups of :meth:`RunReport.rows`.

    Returns
    -------
    list of tuple
        ``(quantity, [(text, numbers of the runs that have it), ...])``, without those that no
        run tells.
    """
    entries = []
    for group in groups:
        rows = [dict(run.rows.get(group, ())) for run in runs]
        for quantity in dict.fromkeys(name for of_run in rows for name in of_run):
            texts = [of_run.get(quantity) for of_run in rows]
            if any(texts):
                missing = _LEFT_OUT.get(quantity, _NOT_KNOWN)
                entries.append((quantity, _groups_of([t or missing for t in texts])))
    return entries


def _groups_of(values):
    """The different ones of the ``values`` of the runs, each with the numbers of its
    runs."""
    groups = []
    for number, value in enumerate(values):
        for other, numbers in groups:
            if _is_same(value, other):
                numbers.append(number)
                break
        else:
            groups.append((value, [number]))
    return groups


def _values_in_words(groups, paths):
    """The different values of a parameter as texts, those of files without the folders that
    they have in common.

    Parameters
    ----------
    groups : list of tuple
        From :func:`_groups_of`.
    paths : list of str
        The full paths of the files are added to it.

    Returns
    -------
    list of tuple
        ``(text, numbers of the runs)``.
    """
    from astroviper.distributed_applications.reports.report import without_directories

    texts = [_value_text(without_directories(value, paths)) for value, _ in groups]
    is_path = [isinstance(x, str) and os.path.isabs(x) for x, _ in groups]
    if len(set(texts)) < len(texts) and any(is_path):
        # Files of one name in different folders.
        files = [
            value for (value, _), chosen in zip(groups, is_path, strict=True) if chosen
        ]
        short = dict(zip(files, _short_paths(files), strict=True))
        texts = [
            repr(short[value]) if chosen else text
            for (value, _), chosen, text in zip(groups, is_path, texts, strict=True)
        ]
    return [(text, numbers) for text, (_, numbers) in zip(texts, groups, strict=True)]


def _value_text(value):
    """The value of a parameter as text."""
    if value is _NOT_GIVEN:
        return "not given"
    return _NOT_KNOWN if value is _NOT_RECORDED else parameter_text(value)


def _is_same(value, other):
    """Whether two parameters are the same."""
    if isinstance(value, np.ndarray) or isinstance(other, np.ndarray):
        return np.array_equal(value, other)
    try:
        return bool(value == other)
    except ValueError:  # what is compared element by element
        return False


def _different_parameters(values, name=""):
    """The parameters that are not the same in all runs.

    Parameters
    ----------
    values : dict
        ``{run: value}`` of the parameter with this ``name``.
    name : str, optional

    Yields
    ------
    name : str
        That of an entry of a dict follows after a point.
    values : dict
        ``{run: value}``.
    """
    if all(isinstance(value, dict) for value in values.values()):
        for key in dict.fromkeys(key for value in values.values() for key in value):
            entries = {run: value.get(key, _NOT_GIVEN) for run, value in values.items()}
            yield from _different_parameters(entries, f"{name}.{key}" if name else key)
        return
    first, *others = values.values()
    if not all(_is_same(first, value) for value in others):
        yield name, values


def _add_entries(document, runs, entries):
    """A table of what :func:`_entries` gives, with a group of rows for each quantity."""
    import pandas as pd

    rows = [
        (
            "" if index else quantity,
            "all"
            if len(numbers) == len(runs)
            else and_text([repr(runs[k].name) for k in numbers]),
            text,
        )
        for quantity, texts in entries
        for index, (text, numbers) in enumerate(texts)
    ]
    document.table(
        pd.DataFrame(rows, columns=["", "runs", "value"]).set_index(["", "runs"]),
        groups=True,
    )
