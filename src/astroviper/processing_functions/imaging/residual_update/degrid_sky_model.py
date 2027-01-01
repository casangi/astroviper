"""The faint pixels of a sky model through a degridder, and the error of this.

:func:`~astroviper.processing_functions.imaging.residual_update.predict_sky_model.predict_sky_model_visibilities`
gives the pixels to these functions that do not go through the direct sum.

The tables of the beams
(:func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term.make_aw_term`)
take up to 2 GiB, and one alone can take more. So they are made, used and dropped for one
channel of the image after the other. Where the channels of the data need tables at more
frequencies than fit into 2 GiB, there is one group of them after the other.

Each time the error is measured, the degridder against the direct sum, for a small part of
the data:

- a few times, spread over the observation, with baselines that hold each antenna, so that
  one antenna with a wrong pointing counts as it does in all data. If none of them points at
  the place that has most of the flux of a mosaic, the error is too large, for a radio galaxy
  ten times: it is relative to the little that these times see;
- the channel of the data that is farthest from the frequency of its table;
- the same flux on a lattice of at most 256 x 256 pixels. The degridder has nearly the same
  relative error for it, because its error depends on where the flux is in the beams, and
  these are much wider than the steps of the lattice. Emission that is wider than these
  steps also has nearly the same visibilities. On baselines that are too long for the
  lattice those of other emission are different, but not brighter or fainter.

Of the effects of measured data
(:mod:`~astroviper.processing_functions.visibility_prediction.data_effects`) the degridder
has the scale of the baselines. The direct sum has all of them, so what the degridder leaves
out is in its error: the mean over a channel or its smoothing, and the mean over an
integration. Means over 2 MHz at 3 GHz take 3e-3 of a source at the half power point in the B
configuration of the VLA, and 4e-2 on the longest baseline. Smoothed channels take about six
times as much.
"""

import math
import time

import numpy as np
import toolviper.utils.logger as logger
import xarray as xr
from scipy.constants import speed_of_light as SPEED_OF_LIGHT

from astroviper.processing_functions.antenna_beams.jones_beams import (
    aperture_diameters,
)
from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
    select_transform_matrix,
)
from astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_image import (
    aw_projection_sizes,
)
from astroviper.processing_functions.imaging.gridders.gridder_bytes import gridder_bytes
from astroviper.processing_functions.imaging.gridders.measurement_sets import (
    degrid_measurement_sets,
)
from astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term import (
    MAX_TABLE_SIZE,
    groups_of_tables,
    make_aw_term,
    radius_for_predictions,
    radius_with_sidelobes,
)
from astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry import (
    add_tangent_plane_geometry,
)
from astroviper.processing_functions.imaging.residual_update.predict_sky_model import (
    VISIBILITY_DIMS,
    SkyModel,
    add_direct_sum,
)
from astroviper.processing_functions.imaging.utils.row_blocks import for_row_blocks
from astroviper.processing_functions.imaging.weight_statistics import used_sample_mask
from astroviper.processing_functions.visibility_prediction.antenna_response import (
    select_antenna_response,
)
from astroviper.processing_functions.visibility_prediction.image_point_sources import (
    STOKES,
)
from astroviper.utils.data_tree import release_data_tree
from astroviper.utils.polarization_labels import polarization_index

# The error of the degridder is measured at this number of times, with baselines that hold
# each antenna this number of times. For a mosaic of the VLASS with pointing errors 5 times
# give the same error as 45.
_N_ERROR_TIME, _N_ERROR_BASELINE = 5, 4
# The lattice for this has at most this number of pixels along each axis of the image, or
# more if its period in the uv plane would be less than this number of times the support of
# the table. With 64 pixels the error of a mosaic of extended emission was wrong by a factor
# of 3, with 256 pixels the measurement takes 1 to 2 s.
_N_LATTICE, _LATTICE_PERIOD = 256, 2.2
# The bytes of a pixel in the plane of a correlation, which is complex64.
_PIXEL_SIZE = 8
# An error of all visibilities of more than this number of tolerances gives a warning.
_ERROR_WARNING = 10.0


def make_degridder(
    ps_xdt,
    img_xds,
    sky_model,
    data,
    setup_products,
    ms_data_group_in_name,
    tolerance,
    is_required,
    processing_function_threads=1,
    *,
    fft_backend="scipy",
    kernels: str | dict | None = None,
):
    """The degridder for the faint pixels of an image, if there can be tables for it.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with ``antenna_xds``. Not changed.
    img_xds : xarray.Dataset
        Image with a reference direction. Not changed.
    sky_model : SkyModel
    data : dict
        ``{name: Data}`` of the Measurement Sets.
    setup_products : dict
        Changed in place: ``degridder_tables`` gets the frequencies of the tables, which
        are the same in all cycles, for each tolerance.
    ms_data_group_in_name : str
        Data group of the Measurement Sets that is imaged.
    tolerance : float
        Allowed error of the tables, rms, in units of the rms of the visibilities.
    is_required : bool
        Whether to raise an error if there can be no table. Else the direct sum has to take
        all pixels, and a warning says why.
    processing_function_threads : int, optional
    fft_backend : str, optional
        As for :func:`~astroviper.processing_functions.imaging.residual_update.predict_sky_model.predict_sky_model_visibilities`.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    Degridder or None

    Raises
    ------
    ValueError
        As :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term.groups_of_tables`,
        if there can be no table. Then nothing is changed.
    """
    plans = setup_products.get("degridder_tables", {})
    table_frequency = plans.get(tolerance)
    if table_frequency is None and tolerance in plans and not is_required:
        return None

    def degrid(parts, image, gcf_xds, planes):
        """The visibilities of the four correlation ``planes`` for parts of the data."""
        return degrid_correlations(
            parts,
            image,
            gcf_xds,
            planes,
            ms_data_group_in_name,
            processing_function_threads,
            fft_backend=fft_backend,
            kernels=kernels,
        )

    def direct_sum(visibility, data, sky_model):
        """Add the exact visibilities of all pixels of a sky model to ``visibility``."""
        add_direct_sum(
            visibility,
            data,
            sky_model,
            None,
            processing_function_threads,
            kernels=kernels,
        )

    degridder = Degridder(
        ps_xdt,
        img_xds,
        sky_model,
        data,
        ms_data_group_in_name,
        tolerance,
        processing_function_threads,
        degrid,
        direct_sum,
    )
    if table_frequency is None:
        try:
            table_frequency = degridder.plan_tables()
        except ValueError as error:
            if is_required:
                raise
            logger.warning(
                "The exact direct sum predicts all pixels of the sky model, which takes "
                f"long for millions of them. The degridder has no tables: {error}"
            )
        setup_products["degridder_tables"] = {**plans, tolerance: table_frequency}
    degridder.table_frequency = table_frequency
    return None if table_frequency is None else degridder


def degrid_correlations(
    parts,
    image,
    gcf_xds,
    planes,
    ms_data_group_in_name,
    processing_function_threads=1,
    tables=None,
    *,
    fft_backend="scipy",
    kernels: str | dict | None = None,
):
    """The visibilities of the images of the four correlations, for parts of the data.

    Parameters
    ----------
    parts : dict
        ``{ms_name: Measurement Set}`` with ``antenna_xds`` and
        ``tangent_plane_geometry_xds``. Not changed.
    image : xarray.Dataset
        With the pixels ``l`` and ``m``, and one frequency, or those of ``gcf_xds`` if
        there are ``tables``. Their values are not used.
    gcf_xds : xarray.Dataset
        Tables of the beams, from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term.make_aw_term`.
    planes : numpy.ndarray or PixelImages, [1, n_plane, 4, n_l, n_m], Jy
        Without ``tables`` one plane, the same for all channels of the data.
    ms_data_group_in_name : str
        Data group of the Measurement Sets with the baselines about the tangent point.
    processing_function_threads : int, optional
    tables : tuple of dict, optional
        ``({ms_name: [n_frequency] int}, {ms_name: [n_plane, n_frequency]})``: the frequency
        of ``gcf_xds``, by its number, from which each channel of the data takes its table,
        and how much each of the ``planes`` counts in it. ``gcf_xds.IMAGE_CHANNEL`` is then
        the number of each frequency. ``None`` (default): the nearest one, and 1.
    fft_backend : str, optional
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    dict
        ``{ms_name: [n_time, n_baseline, n_frequency, n_correlation]}`` complex128, NaN for
        what the degridder cannot predict.
    """
    parts = {ms_name: part.copy() for ms_name, part in parts.items()}
    time_map, frequency_map, polarization_map = {}, {}, {}
    for ms_name, part in parts.items():
        shape = [part.sizes[dim] for dim in VISIBILITY_DIMS]
        # What the degridder leaves out stays NaN.
        part["VISIBILITY_CYCLE_MODEL"] = xr.DataArray(
            np.full(shape, np.nan, dtype=np.complex128), dims=VISIBILITY_DIMS
        )
        time_map[ms_name] = np.zeros(part.sizes["time"], dtype=np.int64)
        frequency_map[ms_name] = np.zeros(part.sizes["frequency"], dtype=np.int64)
        polarization_map[ms_name] = polarization_index(part.polarization.values)
    channel_factor = None
    if tables is not None:
        frequency_map, channel_factor = tables
    degrid_measurement_sets(
        "aw_projection",
        parts,
        image,
        gcf_xds,
        planes,
        time_map,
        frequency_map,
        polarization_map,
        ms_data_group_in_name,
        "cycle_model",
        {"correlated_data": "VISIBILITY_CYCLE_MODEL"},
        True,
        # The table sets the size of the uv grid.
        None,
        processing_function_threads,
        "Predicted faint pixels of the sky model with a degridder.",
        channel_factor=channel_factor,
        fft_backend=fft_backend,
        kernels=kernels,
    )
    visibilities = {
        ms_name: part.VISIBILITY_CYCLE_MODEL.values for ms_name, part in parts.items()
    }
    for part in parts.values():
        release_data_tree(part)
    return visibilities


def degridder_bytes(
    img_xds,
    pointing_lm,
    packed_beam_models,
    tolerance,
    visibility_shape,
    n_table_frequency=1,
    processing_function_threads=1,
    *,
    kernels: str | dict | None = None,
):
    """Largest memory of the degridder beside the images and the data. An application needs
    it before it reads the data, for the number of its tasks.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image, or a window of it. Its pixels are used, and its lowest frequency, where the
        beams are widest.
    pointing_lm : numpy.ndarray, [n_pointing, 2]
        Direction cosines ``(l, m)`` in which the antennas point.
    packed_beam_models : list of dict
        With one channel, at the lowest frequency of the image.
    tolerance : float
        ``convolution_function_tolerance`` of ``visibility_prediction_params``.
    visibility_shape : sequence of int
        ``(n_row, n_frequency, n_correlation)`` of all data of a channel of the image. A row
        is a time and a baseline.
    n_table_frequency : int, optional
        Largest number of tables for a channel of the image. With a tolerance of 1e-4 each
        channel of the data needs its own. Those in memory at a time have at most 2 GiB,
        unless one alone has more.
    processing_function_threads : int, optional
        Number of threads handed to the per-processing-function (C++ / FFT)
        kernels.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    int
        Bytes, for any number of channels of the image. They are the uv planes and the work
        arrays, the tables, the images of the four correlations, and the visibilities of the
        faint pixels. A sky with Taylor terms needs no such images, and has the visibilities
        of more channels in their place.

    Raises
    ------
    ValueError
        If there can be no table with these beam models.
    """
    beam_radius = radius_with_sidelobes(
        dict(enumerate(packed_beam_models)),
        float(np.min(img_xds.frequency.values)),
        img_xds,
        pointing_lm,
        tolerance,
        processing_function_threads,
    )
    n_uv, table = aw_projection_sizes(
        img_xds,
        pointing_lm,
        packed_beam_models,
        16,
        tolerance,
        beam_radius,
        processing_function_threads,
    )
    planes = (1, 1, len(STOKES), img_xds.sizes["l"], img_xds.sizes["m"])
    _, of_gridder = gridder_bytes(
        "aw_projection",
        planes,
        np.complex64,
        n_uv,
        visibility_shape,
        has_jones_matrices=True,
        processing_function_threads=processing_function_threads,
        kernels=kernels,
    )
    # One table can be larger than the limit, which does not know how far w widens it.
    of_tables = max(table, min(n_table_frequency * table, MAX_TABLE_SIZE))
    of_visibilities = math.prod(visibility_shape) * np.dtype(np.complex128).itemsize
    return of_gridder + of_tables + math.prod(planes) * _PIXEL_SIZE + of_visibilities


class Degridder:
    """The data and the tables for the predictions of faint pixels. The parameters are those
    of :func:`make_degridder`, which also gives it ``table_frequency``, and its functions
    ``degrid(parts, image, gcf_xds, planes)`` and
    ``direct_sum(visibility, data, sky_model)``."""

    def __init__(
        self,
        ps_xdt,
        img_xds,
        sky_model,
        data,
        ms_data_group_in_name,
        tolerance,
        processing_function_threads,
        degrid,
        direct_sum,
    ):
        self.sky_model, self.data = sky_model, data
        self.ms_data_group = ms_data_group_in_name
        self.tolerance = tolerance
        self.threads = processing_function_threads
        self._degrid, self._add_direct_sum = degrid, direct_sum
        #: ``{image channel: groups of table frequencies}``, from :meth:`plan_tables`.
        self.table_frequency = None
        # The same for all Measurement Sets.
        response = next(iter(data.values())).antenna_response
        self.mueller_selection = response["mueller_selection"]
        self.basis = "circular" if response["circular_receptors"] else "linear"
        # The data trees that this object makes, for release().
        self._trees = []
        self.ps_xdt = _with_geometry(
            ps_xdt,
            img_xds,
            {ms_name: of_ms.antenna_response for ms_name, of_ms in data.items()},
            ms_data_group_in_name,
        )
        # The samples that are imaged: only they count in the error.
        self.is_used = {
            ms_name: used_sample_mask(ms_xdt, ms_data_group_in_name)
            for ms_name, ms_xdt in ps_xdt.items()
        }

    def release(self):
        """Take the data trees of this object apart, when it is not used any more. They would
        keep the uvw coordinates of the data in memory until a full garbage collection."""
        for ms_xdt in (*self.ps_xdt.values(), *self._trees):
            release_data_tree(ms_xdt)

    def _part_of_ms(self, ms_xdt, **numbers):
        """A Measurement Set with some of its times, baselines and channels."""

        def select(node):
            return node.to_dataset(inherit=False).isel(numbers, missing_dims="ignore")

        part = xr.DataTree(
            select(ms_xdt),
            children={
                name: xr.DataTree(select(child))
                for name, child in ms_xdt.children.items()
            },
        )
        self._trees.append(part)
        return part

    def plan_tables(self):
        """The frequencies (Hz) of the tables for each channel of the image with data, as a
        list of groups ``[n_frequency]``, of which one is in memory at a time."""
        return {
            channel: groups_of_tables(
                *self._select(
                    {
                        ms_name: np.flatnonzero(of_ms.image_channel == channel)
                        for ms_name, of_ms in self.data.items()
                    }
                ),
                mueller_selection=self.mueller_selection,
                tolerance=self.tolerance,
                processing_function_threads=self.threads,
            )
            for channel in self.sky_model.image_channels.tolist()
        }

    def add_pixels(self, visibilities, pixels):
        """Add the visibilities of some pixels, and measure the error of the degridder.

        Parameters
        ----------
        visibilities : dict
            ``{ms_name: [n_time, n_baseline, n_frequency, n_correlation]}`` with those of
            the other pixels. Changed in place. What the degridder cannot predict becomes
            NaN: the visibilities of an antenna without a direction, or of a baseline that
            is not finite.
        pixels : numpy.ndarray, [n_l, n_m] bool

        Returns
        -------
        measured : dict
            - ``error`` ``[n_image_channel]``: the rms of the difference from the direct
              sum over the rms of the direct sum, NaN for a channel without used data;
            - ``share`` ``[n_image_channel]``: the rms of the visibilities of ``pixels``
              over that of all pixels, for the same part of the data;
            - ``table_size``: bytes of the largest tables that are in memory at a time;
            - ``table_distance``, Hz: the largest distance of a channel of the data from
              the frequency of its table.
        timing : dict
            Seconds of ``T_degridder_table``, ``T_degridder`` and ``T_degridder_error``.
        """
        self.timing = dict.fromkeys(
            ("T_degridder_table", "T_degridder", "T_degridder_error"), 0.0
        )
        # Of the difference, of the direct sum, of these pixels and of all pixels.
        squares = np.zeros((4, len(self.sky_model.planes)))
        size, distance = [], []
        for channel, groups in self.table_frequency.items():
            start = time.time()
            planes = _correlation_planes(
                self.sky_model, channel, pixels, self.basis, self.threads
            )
            self.timing["T_degridder"] += time.time() - start
            for group, channels in zip(
                groups, self._channels_of_groups(channel, groups), strict=True
            ):
                of_group = self._add_with_tables(
                    visibilities, channel, pixels, planes, group, channels
                )
                squares[:, channel] += of_group[0]
                size.append(of_group[1])
                distance.append(of_group[2])
            # The planes of two channels are not in memory at the same time.
            del planes
        difference, exact, of_pixels, of_all = squares
        measured = {
            "error": _root_of_ratio(difference, exact),
            "share": _root_of_ratio(of_pixels, of_all),
            "table_size": max(size),
            "table_distance": max(distance),
        }
        return measured, self.timing

    def _channels_of_groups(self, channel, groups):
        """For each group of tables ``{ms_name: numbers}``, the channels of the data that are
        nearest to one of its frequencies."""
        table_frequency = np.concatenate(groups)
        group_of_table = np.repeat(np.arange(len(groups)), [len(g) for g in groups])
        of_groups = [{} for _ in groups]
        for ms_name, of_ms in self.data.items():
            channels = np.flatnonzero(of_ms.image_channel == channel)
            difference = np.subtract.outer(of_ms.frequency[channels], table_frequency)
            nearest = group_of_table[np.argmin(np.abs(difference), axis=1)]
            for i_group, of_group in enumerate(of_groups):
                of_group[ms_name] = channels[nearest == i_group]
        return of_groups

    def _select(self, channels):
        """The first arguments of :func:`make_aw_term` for some channels of the data,
        ``{ms_name: numbers}``. A Measurement Set without a channel is left out."""
        channels = {ms_name: c for ms_name, c in channels.items() if c.size}
        parts = {
            ms_name: self._part_of_ms(self.ps_xdt[ms_name], frequency=c)
            for ms_name, c in channels.items()
        }
        responses = {
            ms_name: select_antenna_response(
                self.data[ms_name].antenna_response, channels=c
            )
            for ms_name, c in channels.items()
        }
        return parts, _image(self.sky_model), responses, self.ms_data_group

    def _make_tables(self, arguments, table_frequency, is_interpolated=False):
        """The tables of the beams at some frequencies, for the data of :meth:`_select`."""
        start = time.time()
        parts, image, responses, _ = arguments
        gcf_xds = make_aw_term(
            *arguments,
            mueller_selection=self.mueller_selection,
            tolerance=self.tolerance,
            beam_radius=radius_for_predictions(
                parts, image, responses, table_frequency, self.tolerance, self.threads
            ),
            table_frequency=table_frequency,
            is_interpolated=is_interpolated,
            processing_function_threads=self.threads,
        )
        self.timing["T_degridder_table"] += time.time() - start
        return gcf_xds

    def _add_with_tables(
        self, visibilities, channel, pixels, planes, table_frequency, channels
    ):
        """Add the visibilities of ``planes`` to ``channels``, ``{ms_name: numbers}``, with
        the tables at some frequencies.

        Returns the ``[4]`` sums of squares of the error, the size of the tables, and the
        largest distance of a channel from its table.
        """
        parts, image, *_ = arguments = self._select(channels)
        gcf_xds = self._make_tables(arguments, table_frequency)

        start = time.time()
        predicted = self._degrid(parts, image, gcf_xds, planes)
        for ms_name, visibility in predicted.items():
            visibilities[ms_name][:, :, channels[ms_name]] += visibility
        self.timing["T_degridder"] += time.time() - start

        start = time.time()
        lattice = _sky_on_a_lattice(
            self.sky_model,
            channel,
            pixels,
            _steps_of_lattice(self.sky_model, gcf_xds, parts),
            self.threads,
        )
        planes_of_lattice = _correlation_planes(
            lattice,
            0,
            np.ones(lattice.planes.shape[2:], bool),
            self.basis,
            self.threads,
        )
        distance = {
            ms_name: np.abs(
                np.subtract.outer(part.frequency.values, table_frequency)
            ).min(axis=1)
            for ms_name, part in parts.items()
        }
        squares = np.zeros(4)
        for sample in self._samples(channels, distance):
            ms_name, i_time, i_channel, baselines, is_used = sample
            number = channels[ms_name][i_channel]
            exact = self._direct_sum(lattice, ms_name, i_time, number, baselines)
            part = self._part_of_ms(
                parts[ms_name],
                time=[i_time],
                baseline_id=baselines,
                frequency=[i_channel],
            )
            found = self._degrid(
                {ms_name: part}, _image(lattice), gcf_xds, planes_of_lattice
            )[ms_name][0, :, 0]
            squares += _sums_of_squares(
                is_used,
                found,
                exact,
                predicted[ms_name][i_time, baselines, i_channel],
                visibilities[ms_name][i_time, baselines, number],
            )
        self.timing["T_degridder_error"] += time.time() - start
        return squares, gcf_xds.A_TERM.nbytes, max(map(np.max, distance.values()))

    def _direct_sum(self, sky_model, ms_name, i_time, channel, baselines):
        """``[n_baseline, n_correlation]``, the exact visibilities of a sky model with one
        channel, at a time and in a channel of the data."""
        of_ms = self.data[ms_name]
        antenna1, antenna2 = of_ms.antenna1[baselines], of_ms.antenna2[baselines]
        antennas = np.unique([antenna1, antenna2])
        sample = of_ms._replace(
            uvw=of_ms.uvw[[i_time]][:, baselines],
            antenna1=np.searchsorted(antennas, antenna1),
            antenna2=np.searchsorted(antennas, antenna2),
            frequency=of_ms.frequency[[channel]],
            image_channel=np.zeros(1, dtype=np.int64),
            antenna_response=select_antenna_response(
                of_ms.antenna_response, [i_time], antennas, [channel]
            ),
        )
        exact = np.zeros((1, baselines.size, 1, of_ms.polarization.size), np.complex128)
        self._add_direct_sum(exact, sample, sky_model)
        return exact[0, :, 0]

    def _samples(self, channels, distance):
        """Yield the parts of the data that the module docstring describes: the name of the
        Measurement Set, the time, the number of the channel in ``channels``, the baselines
        ``[n]``, and which of their correlations are used, ``[n, n_correlation]`` bool."""
        times = []
        for ms_name, of_ms in distance.items():
            i_channel = int(np.argmax(of_ms))
            is_used = self.is_used[ms_name][:, :, channels[ms_name][i_channel]]
            times += [
                (ms_name, i_time, i_channel, is_used[i_time])
                for i_time in np.flatnonzero(is_used.any(axis=(1, 2)))
            ]
        n_time = min(len(times), _N_ERROR_TIME)
        for i in np.linspace(0, len(times) - 1, n_time).astype(int):
            ms_name, i_time, i_channel, is_used = times[i]
            baselines = _baselines_of_all_antennas(
                self.data[ms_name].antenna1,
                self.data[ms_name].antenna2,
                is_used.any(axis=1),
            )
            yield ms_name, i_time, i_channel, baselines, is_used[baselines]

    def warning_of_error(self, measured, image_frequency, flux_of_pixels):
        """What to tell the user if the degridder has more error in the visibilities than its
        tolerance.

        Parameters
        ----------
        measured : dict
            From :meth:`add_pixels`.
        image_frequency : numpy.ndarray, [n_image_channel], Hz
        flux_of_pixels : tuple of numpy.ndarray, [n_image_channel, n_stokes], Jy
            Sums of the model over the pixels of the degridder, and over all.

        Returns
        -------
        str or None
            ``None`` if the error is small enough.
        """
        # NaN where nothing was measured.
        of_all = np.nan_to_num(measured["error"] * measured["share"])
        channel = int(np.argmax(of_all))
        if of_all[channel] <= _ERROR_WARNING * self.tolerance:
            return None
        error = measured["error"][channel]
        pointing, angle, diameter = _differences_of_antennas(self.data, self.ps_xdt)
        # What the pointings do, from exact visibilities: the first term is there for beams
        # with squint, leakage or a phase. And the most that the angles can do.
        offset = pointing * diameter * image_frequency[channel] / SPEED_OF_LIGHT
        is_enough = error < 3.0 * (0.1 * offset + 0.7 * offset**2 + angle)
        reason = (
            "The degridder takes the mean of the pointings and of the parallactic angles of "
            "two antennas"
            if is_enough
            else "This comes from the tables of the beam models, because the pointings and "
            "the parallactic angles of two antennas are too similar for it"
        )
        if any(
            {"channel_width", "uvw_rotation", "pointing_motion"}
            & of_ms.antenna_response.keys()
            for of_ms in self.data.values()
        ):
            reason = (
                "The degridder leaves out the mean over a channel or its smoothing, and the "
                "mean over an integration, for which data_effects ask, and it takes the mean "
                "of the pointings and of the parallactic angles of two antennas"
            )
        faint, total = (of_model[channel, 0] for of_model in flux_of_pixels)
        return (
            "The degridder predicts the faint pixels of the sky model with an error of "
            f"{error:.1e} of their visibilities (rms), {of_all[channel]:.1e} of all, at "
            f"{image_frequency[channel] / 1e9:.6g} GHz. These pixels have {faint:.3g} Jy of the "
            f"{total:.3g} Jy in the pixels of the model in Stokes {self.sky_model.stokes[0]}. {reason}. "
            f"They differ by {np.degrees(pointing) * 3600.0:.2g} arcsec and "
            f"{np.degrees(angle):.2g} degrees (rms), and the data are up to "
            f"{measured['table_distance'] / 1e6:.3g} MHz from the frequency of their "
            "table. A larger n_dft_pixels in visibility_prediction_params takes more "
            "pixels to the exact direct sum, and predict='dft' takes all."
        )


def _differences_of_antennas(data, ps_xdt):
    """Rms difference of the pointings (direction cosine) and of the parallactic angles (rad)
    of the two antennas of a baseline, where both have data, and the largest diameter (m) of
    an antenna."""
    squares, diameter = [], 0.0
    for ms_name, of_ms in data.items():
        pair = np.stack([of_ms.antenna1, of_ms.antenna2])
        geometry_xds = ps_xdt[ms_name]["tangent_plane_geometry_xds"]
        pointing = np.diff(geometry_xds.POINTING_LM.values[:, pair], axis=1)
        angle = of_ms.antenna_response["parallactic_angle"][:, pair]
        # The same angle can have two values, a turn apart.
        angle = np.angle(np.exp(1j * np.diff(angle, axis=1)))
        of_pointing = np.sum(pointing**2, axis=-1).ravel()
        squares.append(
            np.stack([of_pointing, angle.ravel() ** 2])[:, np.isfinite(of_pointing)]
        )
        diameter = max(
            diameter,
            *(
                aperture_diameters(model)[1]
                for model in of_ms.antenna_response["beam_models"]
            ),
        )
    return *np.sqrt(np.mean(np.concatenate(squares, axis=1), axis=1)), diameter


def _with_geometry(ps_xdt, img_xds, antenna_responses, ms_data_group_in_name):
    """New Measurement Sets with what the degridder needs: the baselines, the antennas and
    ``tangent_plane_geometry_xds``. They do not hold visibilities, which could then not be
    freed."""
    with_geometry = {ms_name: ms_xdt.copy() for ms_name, ms_xdt in ps_xdt.items()}
    add_tangent_plane_geometry(
        {
            ms_name: ms_xdt
            for ms_name, ms_xdt in with_geometry.items()
            if "tangent_plane_geometry_xds" not in ms_xdt.children
        },
        img_xds,
        antenna_responses,
        ms_data_group_in_name,
    )
    parts = {}
    for ms_name, ms_xdt in with_geometry.items():
        data_group = ms_xdt.attrs["data_groups"][ms_data_group_in_name]
        dataset = ms_xdt.to_dataset()
        dataset = dataset.drop_vars(set(dataset.data_vars) - {data_group["uvw"]})
        dataset.attrs = {"data_groups": {ms_data_group_in_name: dict(data_group)}}
        parts[ms_name] = xr.DataTree(
            dataset,
            children={
                name: xr.DataTree(ms_xdt[name].to_dataset(inherit=False))
                for name in ("antenna_xds", "tangent_plane_geometry_xds")
            },
        )
        release_data_tree(ms_xdt)
    return parts


def _image(sky_model):
    """An image with the pixels of a sky model and one channel, whose frequency is not used:
    the tables have their own."""
    return xr.Dataset(
        coords={"frequency": [np.nan], "l": sky_model.l, "m": sky_model.m}
    )


def _flux_densities(sky_model, channel, pixels, rows):
    """``[4, n_row, n_m]`` float64, Jy: Stokes I, Q, U and V of the ``pixels`` in some rows
    of a channel of the image, and 0 in the others."""
    beam = sky_model.primary_beam[channel, rows]
    flux = np.zeros((len(STOKES), *beam.shape))
    for name, plane in zip(
        sky_model.stokes, sky_model.planes[channel, :, rows], strict=True
    ):
        # The primary beam can be 0 where the model is 0.
        np.divide(
            plane,
            beam,
            out=flux[STOKES.index(name)],
            where=pixels[rows] & (plane != 0),
            dtype=np.float64,
        )
    return flux


def _correlation_planes(
    sky_model, channel, pixels, polarization_basis, processing_function_threads
):
    """``[1, 1, 4, n_l, n_m]`` complex64, Jy: the flux densities of the pixels of a channel
    in the four correlations, relative to the axis ``m`` of the image.

    Planes without flux are never written, so they take no memory.
    """
    matrix, _, _ = select_transform_matrix(frozenset(STOKES), polarization_basis)
    planes = np.zeros((1, 1, 4, *pixels.shape), dtype=np.complex64)

    def fill(rows):
        flux = _flux_densities(sky_model, channel, pixels, rows)
        for correlation, stokes in np.argwhere(matrix):
            if flux[stokes].any():
                planes[0, 0, correlation, rows] += (
                    matrix[correlation, stokes] * flux[stokes]
                )

    for_row_blocks(fill, pixels.shape, processing_function_threads)
    return planes


def _steps_of_lattice(sky_model, gcf_xds, ps_xdt):
    """The steps along ``l`` and ``m`` of the lattice, in pixels. The kernel must fit into
    its period in the uv plane."""
    of_table = gcf_xds.SUPPORT.max("w") / gcf_xds.TABLE_FREQUENCY
    period = _LATTICE_PERIOD * float(of_table.max())
    # A pointing far from the tangent point makes the beam narrower.
    square, frequency = 0.0, 0.0
    for ms_xdt in ps_xdt.values():
        pointing_lm = ms_xdt["tangent_plane_geometry_xds"].POINTING_LM.values
        of_ms = np.sum(pointing_lm**2, axis=-1)
        square = np.max(of_ms, initial=square, where=np.isfinite(of_ms))
        frequency = max(frequency, ms_xdt.frequency.values.max())
    period *= frequency / np.sqrt(1.0 - square)
    return [
        max(
            1,
            min(
                int(1.0 / (period * abs(axis[1] - axis[0]))),
                int(np.ceil(axis.size / _N_LATTICE)),
            ),
        )
        for axis in (sky_model.l, sky_model.m)
    ]


def _sky_on_a_lattice(sky_model, channel, pixels, steps, processing_function_threads):
    """The pixels of a channel as a sky model with one channel, in which one pixel has the
    flux density of ``steps[0] x steps[1]`` pixels, and its place is in their middle."""
    first = [np.arange(0, n, step) for n, step in zip(pixels.shape, steps, strict=True)]
    of_rows = np.zeros((len(STOKES), pixels.shape[0], first[1].size))

    def add(rows):
        flux = _flux_densities(sky_model, channel, pixels, rows)
        of_rows[:, rows] = np.add.reduceat(flux, first[1], axis=2)

    for_row_blocks(add, pixels.shape, processing_function_threads)
    return _model_on_a_lattice(
        np.add.reduceat(of_rows, first[0], axis=1), sky_model, steps
    )


def _model_on_a_lattice(planes, sky_model, steps):
    """The sums ``planes``, ``[4, n_l, n_m]`` in Jy, over ``steps[0] x steps[1]`` pixels of a
    sky model as one with one channel. The place of a sum is the middle of its pixels."""
    l, m = (  # noqa: E741
        axis[0] + (axis[1] - axis[0]) * (step * np.arange(n) + step // 2)
        for axis, n, step in zip(
            (sky_model.l, sky_model.m), planes.shape[1:], steps, strict=True
        )
    )
    # The middle can be outside of the celestial sphere.
    planes[:, l[:, None] ** 2 + m**2 >= 1.0] = 0.0
    return SkyModel(
        planes[None],
        np.array(STOKES),
        np.ones((1, l.size, m.size)),
        l,
        m,
        sky_model.reference_direction,
        sky_model.frame,
        np.zeros(1, dtype=np.int64),
    )


def _baselines_of_all_antennas(antenna1, antenna2, is_used):
    """Numbers of used baselines that hold each antenna ``_N_ERROR_BASELINE`` times or more,
    or as often as the data have it. They have all lengths and directions."""
    baselines = np.random.default_rng(0).permutation(np.flatnonzero(is_used))
    pairs = np.stack([antenna1, antenna2])[:, baselines]
    chosen = [
        baselines[np.flatnonzero((pairs == antenna).any(axis=0))[:_N_ERROR_BASELINE]]
        for antenna in np.unique(pairs)
    ]
    return np.unique(np.concatenate(chosen))


def _sums_of_squares(is_used, found, exact, of_pixels, of_all):
    """``[4]``, for a part of the data: the sums of the squares of the error, of the direct
    sum, of the pixels of the degridder and of all pixels."""
    is_known = is_used & np.isfinite(found)
    return np.array(
        [
            np.sum(np.abs(values) ** 2, where=is_known, dtype=np.float64)
            for values in (found - exact, exact, of_pixels, of_all)
        ]
    )


def _root_of_ratio(numerator, denominator):
    """The square root of the ratio, NaN where the denominator is 0."""
    ratio = np.full(denominator.shape, np.nan)
    np.divide(numerator, denominator, out=ratio, where=denominator > 0)
    return np.sqrt(ratio)
