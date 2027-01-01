"""The faint pixels of a sky model with Taylor terms through a degridder.

:func:`~astroviper.processing_functions.imaging.residual_update.predict_taylor_sky.predict_taylor_sky`
gives the pixels to these functions that do not go through the direct sum. They work as those
of :mod:`~astroviper.processing_functions.imaging.residual_update.degrid_sky_model`, with two
differences:

- The sky has another flux density in each channel of the data, the sum over its Taylor
  terms. With ``x`` of a channel (:func:`~astroviper.processing_functions.imaging.utils.taylor_planes.taylor_variable`)
  its visibilities are::

      V(nu) = sum_t x(nu)^t V_t(nu)

  where ``V_t`` are those of the image of a term. So some channels of the data share the
  images and the FFTs of the terms. They are as many as fit into the memory of the full
  images of the four correlations, which this module does without.
- The tables of the beams are made for a few channels of the data
  (:func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term.groups_of_tables`).
  A channel between two of them, ``nu_1 < nu < nu_2``, takes both::

      V(nu) = (1 - a) V_1(nu) + a V_2(nu)        a = (nu - nu_1) / (nu_2 - nu_1)

  The gridder makes the beams of a table narrower or wider by the ratio of the two
  frequencies, so ``V_1`` and ``V_2`` differ only where the beams change in another way.

The error of the degridder is measured for the channel of the data that is farthest from its
tables. It also says in which pixels it would make the largest error
(:meth:`TaylorDegridder.error_of_pixels`), for the choice of those of the direct sum.
"""

import time
from typing import NamedTuple

import numpy as np
import toolviper.utils.logger as logger
import xarray as xr
from scipy.constants import speed_of_light as SPEED_OF_LIGHT
from scipy.spatial import cKDTree

from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
    select_transform_matrix,
)
from astroviper.processing_functions.imaging.gridders.aw_projection.pixel_images import (
    PixelImages,
)
from astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term import (
    groups_of_tables,
    tables_beside,
)
from astroviper.processing_functions.imaging.residual_update.degrid_sky_model import (
    Degridder,
    _correlation_planes,
    _model_on_a_lattice,
    _root_of_ratio,
    _steps_of_lattice,
    _sums_of_squares,
    degrid_correlations,
)
from astroviper.processing_functions.imaging.residual_update.predict_sky_model import (
    add_direct_sum,
)
from astroviper.processing_functions.imaging.utils import taylor_planes
from astroviper.processing_functions.imaging.utils.row_blocks import for_row_blocks
from astroviper.processing_functions.visibility_prediction.image_point_sources import (
    STOKES,
)

# Lengths of baselines that stand for all of a Measurement Set in error_of_pixels.
_N_LENGTHS = 16
# Of a pixel in the images of the four correlations, in single precision.
_BYTES_OF_PIXEL = len(STOKES) * np.dtype(np.complex64).itemsize


class TaylorSky(NamedTuple):
    """The pixels of a sky model with Taylor terms."""

    #: ``[n_pixel, n_taylor_terms, 4]``, Jy, Stokes I, Q, U and V without a primary beam. Q
    #: and U are relative to the axis ``m`` of the image.
    flux: np.ndarray
    #: ``[n_pixel]``, their numbers on the axes ``l`` and ``m``.
    l_index: np.ndarray
    m_index: np.ndarray
    l: np.ndarray  # noqa: E741
    m: np.ndarray
    reference_direction: np.ndarray
    frame: str
    reference_frequency: float
    taylor_variable: str
    stokes: tuple = STOKES

    def select(self, pixels):
        """The sky with some of the pixels, ``[n_pixel]`` bool."""
        return self._replace(
            flux=self.flux[pixels],
            l_index=self.l_index[pixels],
            m_index=self.m_index[pixels],
        )

    def at(self, frequency):
        """``[n_pixel, 4]``, Jy, the flux densities at a frequency (Hz)."""
        x = taylor_planes.taylor_variable(
            frequency, self.reference_frequency, self.taylor_variable
        )
        return np.einsum("pts,t->ps", self.flux, x ** np.arange(self.flux.shape[1]))


def make_taylor_degridder(
    ps_xdt,
    img_xds,
    sky,
    data,
    ms_data_group_in_name,
    tolerance,
    is_required,
    processing_function_threads=1,
    *,
    fft_backend="scipy",
    kernels: str | dict | None = None,
):
    """The degridder for the faint pixels of a continuum image, if it can have tables.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with ``antenna_xds``. Not changed.
    img_xds : xarray.Dataset
        With the pixels and the reference direction of the image. Not changed.
    sky : TaylorSky
    data : dict
        ``{name: Data}`` of the Measurement Sets, with all channels to predict.
    ms_data_group_in_name : str
        Data group of the Measurement Sets that is imaged.
    tolerance : float
        Allowed error of the tables, rms, in units of the rms of the visibilities.
    is_required : bool
        Whether to raise an error if there can be no table. Else the direct sum has to take
        all pixels.
    processing_function_threads : int, optional
    fft_backend : str, optional
        As for :func:`~astroviper.processing_functions.imaging.residual_update.predict_taylor_sky.predict_taylor_sky`.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    TaylorDegridder or None

    Raises
    ------
    ValueError
        As :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term.groups_of_tables`,
        if there can be no table.
    """

    def degrid(parts, image, gcf_xds, planes, tables):
        """The visibilities of the four correlation ``planes`` for parts of the data."""
        return degrid_correlations(
            parts,
            image,
            gcf_xds,
            planes,
            ms_data_group_in_name,
            processing_function_threads,
            tables,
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

    degridder = TaylorDegridder(
        ps_xdt,
        img_xds,
        sky,
        data,
        ms_data_group_in_name,
        tolerance,
        processing_function_threads,
        degrid,
        direct_sum,
    )
    try:
        degridder.table_frequency = degridder.plan_tables()
    except ValueError as error:
        degridder.release()
        if is_required:
            raise
        # The application has said it before the run.
        logger.debug(
            f"The direct sum predicts all {len(sky.flux)} pixels of the sky model at "
            f"{degridder.frequency[0] / 1e9:.6g} GHz. The degridder has no tables: {error}"
        )
        return None
    return degridder


class TaylorDegridder(Degridder):
    """The data and the tables for the predictions of the faint pixels of a
    :class:`TaylorSky`, which is ``sky_model``. The last argument of the function ``degrid``
    is ``tables`` of
    :func:`~astroviper.processing_functions.imaging.residual_update.degrid_sky_model.degrid_correlations`."""

    def __init__(self, *arguments):
        super().__init__(*arguments)
        #: ``[n_frequency]``, Hz, the channels of all Measurement Sets.
        self.frequency = np.unique(
            np.concatenate([of_ms.frequency for of_ms in self.data.values()])
        )

    def plan_tables(self):
        """The frequencies (Hz) of the tables, as a list of groups ``[n_frequency]``, of which
        one is in memory at a time. One of them has both tables of a channel."""
        return groups_of_tables(
            *self._select(self._channels_at(self.frequency)),
            mueller_selection=self.mueller_selection,
            tolerance=self.tolerance,
            processing_function_threads=self.threads,
            is_interpolated=True,
        )

    def add_pixels(self, visibilities, pixels):
        """Add the visibilities of some pixels, and measure the error of the degridder.

        Parameters
        ----------
        visibilities : dict
            ``{ms_name: [n_time, n_baseline, n_frequency, n_correlation]}`` with those of
            the other pixels. Changed in place. What the degridder cannot predict becomes
            NaN.
        pixels : numpy.ndarray, [n_pixel] bool

        Returns
        -------
        measured : dict
            As that of
            :meth:`~astroviper.processing_functions.imaging.residual_update.degrid_sky_model.Degridder.add_pixels`,
            with one value for ``error`` and ``share``, and with ``frequency``, ``[1]`` in
            Hz, the channel of the data for which they are.
        timing : dict
            Seconds of ``T_degridder_table``, ``T_degridder`` and ``T_degridder_error``.
        """
        self.timing = dict.fromkeys(
            ("T_degridder_table", "T_degridder", "T_degridder_error"), 0.0
        )
        sky = self.sky_model.select(pixels)
        to_measure, distance = self._channel_to_measure()
        size, first = [], 0
        for group in self.table_frequency:
            begin, end = np.searchsorted(self.frequency, group[[0, -1]])
            # The tables have the beams of the channels at their frequencies.
            gcf_xds = self._make_tables(
                self._select(self._channels_at(self.frequency[begin : end + 1])),
                group,
                is_interpolated=True,
            )
            size.append(gcf_xds.A_TERM.nbytes)
            # By this number a channel names the frequency of its table.
            gcf_xds["IMAGE_CHANNEL"] = ("frequency", np.arange(group.size))
            # A channel at the frequency that two groups have in common goes with the first.
            numbers, first = np.arange(first, end + 1), end + 1
            for batch in self._batches(numbers):
                start = time.time()
                found = self._predict_channels(sky, gcf_xds, group, batch)
                for ms_name, (channels, predicted) in found.items():
                    _add_channels(
                        visibilities[ms_name], channels, predicted, self.threads
                    )
                self.timing["T_degridder"] += time.time() - start
                if to_measure in batch:
                    start = time.time()
                    squares = self._squares_of_channel(
                        visibilities, sky, to_measure, gcf_xds, group, found
                    )
                    self.timing["T_degridder_error"] += time.time() - start
                del found
            # The tables of two groups are not in memory at the same time.
            del gcf_xds
        difference, exact, of_pixels, of_all = squares
        measured = {
            "error": _root_of_ratio(difference, exact),
            "share": _root_of_ratio(of_pixels, of_all),
            "frequency": self.frequency[[to_measure]],
            "table_size": max(size),
            "table_distance": distance,
        }
        return measured, self.timing

    def error_of_pixels(self):
        """``[n_pixel]``, the error of the degridder for a source of 1 Jy in each pixel of the
        sky, rms: the tolerance, and what the mean over a channel, or its smoothing, and the
        mean over an integration take of the source. So the direct sum can get the pixels with
        the largest errors. ``None`` if the data have no such effect: it is then the same in
        all pixels.

        With the distance ``theta`` from the nearest phase centre and the length ``b`` of a
        baseline along u and v, in m, the small losses are::

            (pi b theta B / c)^2 / 6                of a channel with the width B,
            (pi b theta B / c)^2                    if such channels were smoothed,
            (pi b theta nu r / c)^2 / 12            of an integration with the turn r,

        the last one for the mean of all directions of the baseline."""
        lm = np.stack(
            [
                self.sky_model.l[self.sky_model.l_index],
                self.sky_model.m[self.sky_model.m_index],
            ],
            axis=-1,
        )
        squares, n_samples = np.zeros(len(lm)), 0
        for ms_name, of_ms in self.data.items():
            response = of_ms.antenna_response
            is_used = self.is_used[ms_name].any(axis=(2, 3))
            if not is_used.any():
                continue
            width = np.max(response.get("channel_width", 0.0))
            factor = (
                1.0 if np.any(response.get("hanning_smoothing", False)) else 1.0 / 6.0
            )
            turn = response.get("uvw_rotation", np.zeros((1, 3)))
            turn_squared = np.nanmean(np.sum(turn**2, axis=-1))
            per_square = (np.pi / SPEED_OF_LIGHT) ** 2 * (
                factor * width**2 + of_ms.frequency.mean() ** 2 * turn_squared / 12.0
            )
            phase_center = self.ps_xdt[ms_name][
                "tangent_plane_geometry_xds"
            ].PHASE_CENTER_LM.values
            phase_center = np.unique(
                phase_center[np.isfinite(phase_center).all(axis=1)], axis=0
            )
            distance, _ = cKDTree(phase_center).query(lm)
            length = np.hypot(*np.moveaxis(of_ms.uvw[is_used][:, :2], -1, 0))
            length = np.nanquantile(length, (np.arange(_N_LENGTHS) + 0.5) / _N_LENGTHS)
            loss = -np.expm1(-per_square * (distance[:, None] * length) ** 2)
            count = np.count_nonzero(is_used)
            squares += count * np.mean(loss**2, axis=1)
            n_samples += count
        if not squares.any():
            return None
        return np.sqrt(self.tolerance**2 + squares / n_samples)

    def _channel_to_measure(self):
        """The number of the channel with used samples that is farthest from its tables, and
        this distance (Hz)."""
        is_used = np.zeros(self.frequency.size, dtype=bool)
        for ms_name, of_ms in self.data.items():
            numbers = np.searchsorted(self.frequency, of_ms.frequency)
            is_used[numbers] |= self.is_used[ms_name].any(axis=(0, 1, 3))
        *_, distance = tables_beside(
            np.unique(np.concatenate(self.table_frequency)), self.frequency
        )
        farthest = int(np.argmax(np.where(is_used, distance, -1.0)))
        return farthest, float(distance[farthest])

    def _channels_at(self, frequency):
        """The numbers of the channels with one of the frequencies, ``{ms_name: numbers}``."""
        return {
            ms_name: np.flatnonzero(np.isin(of_ms.frequency, frequency))
            for ms_name, of_ms in self.data.items()
        }

    def _batches(self, numbers):
        """The ``numbers`` of some channels in parts that are predicted at once. The
        visibilities of a part, one array for each table and a copy of them, have the memory
        of the full images of the four correlations, or they are those of one channel."""
        itemsize = np.dtype(np.complex128).itemsize
        of_channel = np.zeros(self.frequency.size)
        for ms_name, of_ms in self.data.items():
            n_time, n_baseline, _, n_correlation = self.is_used[ms_name].shape
            n_bytes = 2 * 2 * n_time * n_baseline * len(STOKES) * itemsize
            of_channel[np.searchsorted(self.frequency, of_ms.frequency)] += n_bytes
        room = _BYTES_OF_PIXEL * self.sky_model.l.size * self.sky_model.m.size
        n_channel = max(1, int(room // of_channel[numbers].max()))
        return [
            numbers[first : first + n_channel]
            for first in range(0, numbers.size, n_channel)
        ]

    def _predict_channels(self, sky, gcf_xds, table_frequency, numbers):
        """The visibilities of ``sky`` in some channels.

        Returns ``{ms_name: (channels, [visibilities, ...])}``: the numbers of the channels of
        a Measurement Set, and for both tables of a channel the visibilities ``[n_time,
        n_baseline, n_channel, n_correlation]``, whose sum is the prediction."""
        frequency = self.frequency[numbers]
        x = taylor_planes.taylor_variable(
            frequency, sky.reference_frequency, sky.taylor_variable
        )
        power = x[:, None] ** np.arange(sky.flux.shape[1])
        flux = sky.flux
        if numbers.size < sky.flux.shape[1]:
            # Then the images of the channels are fewer than those of the terms.
            flux = np.einsum("pts,ct->pcs", sky.flux, power)
            power = np.eye(numbers.size)
        matrix, _, _ = select_transform_matrix(frozenset(STOKES), self.basis)
        planes = PixelImages(
            np.einsum("pts,cs->tcp", flux, matrix).astype(np.complex64),
            sky.l_index,
            sky.m_index,
            (sky.l.size, sky.m.size),
        )
        return self._predict_planes(
            planes, power, sky, gcf_xds, table_frequency, numbers
        )

    def _predict_planes(
        self, planes, power, sky_model, gcf_xds, table_frequency, numbers, samples=None
    ):
        """As :meth:`_predict_channels`, for images ``planes`` with the pixels of
        ``sky_model``, of which each counts by its ``power [n_channel, n_plane]`` in a channel.
        ``samples`` are the numbers of the times and baselines to predict of a Measurement
        Set, ``{ms_name: {"time": ..., "baseline_id": ...}}``."""
        tables, factors, _ = tables_beside(table_frequency, self.frequency[numbers])
        # Every channel is at a table, or between two.
        n_table = 1 + int(factors[:, 1].any())
        channels = self._channels_at(self.frequency[numbers])
        if samples is not None:
            channels = {ms_name: channels[ms_name] for ms_name in samples}
        channels = {ms_name: c for ms_name, c in channels.items() if c.size}
        # The channels are there once for each table.
        parts, *_ = self._select(
            {ms_name: np.tile(c, n_table) for ms_name, c in channels.items()}
        )
        of_channel, counts = {}, {}
        for ms_name, c in channels.items():
            if samples is not None:
                parts[ms_name] = self._part_of_ms(parts[ms_name], **samples[ms_name])
            number = np.searchsorted(
                self.frequency[numbers], self.data[ms_name].frequency[c]
            )
            of_channel[ms_name] = tables[number, :n_table].T.ravel()
            counts[ms_name] = np.concatenate(
                [power[number].T * factors[number, i] for i in range(n_table)], axis=1
            )
        image = xr.Dataset(
            coords={
                "frequency": gcf_xds.frequency.values,
                "l": sky_model.l,
                "m": sky_model.m,
            }
        )
        found = self._degrid(parts, image, gcf_xds, planes, (of_channel, counts))
        return {
            ms_name: (channels[ms_name], np.split(visibility, n_table, axis=2))
            for ms_name, visibility in found.items()
        }

    def _squares_of_channel(
        self, visibilities, sky, number, gcf_xds, table_frequency, found
    ):
        """``[4, 1]``, sums of the squares over a part of the data of a channel: of the error
        of the degridder, of the direct sum, of the pixels of ``sky``, whose visibilities are
        in ``found`` of :meth:`_predict_channels`, and of all pixels. The first two are for
        the flux of the pixels on a lattice."""
        channels = {
            ms_name: channel
            for ms_name, channel in self._channels_at(self.frequency[number]).items()
            if channel.size
        }
        parts, *_ = self._select(channels)
        steps = _steps_of_lattice(sky, gcf_xds, parts)
        shape = [
            -(-axis.size // step)
            for axis, step in zip((sky.l, sky.m), steps, strict=True)
        ]
        sums = np.zeros((len(STOKES), *shape))
        place = sky.l_index // steps[0], sky.m_index // steps[1]
        for of_stokes, flux in zip(sums, sky.at(self.frequency[number]).T, strict=True):
            np.add.at(of_stokes, place, flux)
        lattice = _model_on_a_lattice(sums, sky, steps)
        planes = _correlation_planes(
            lattice, 0, np.ones(shape, bool), self.basis, self.threads
        )
        squares = np.zeros(4)
        for ms_name, i_time, _, baselines, is_used in self._samples(
            channels, {ms_name: np.zeros(1) for ms_name in channels}
        ):
            channel = channels[ms_name][0]
            ((_, on_lattice),) = self._predict_planes(
                planes,
                np.ones((1, 1)),
                lattice,
                gcf_xds,
                table_frequency,
                np.array([number]),
                {ms_name: {"time": [i_time], "baseline_id": baselines}},
            ).values()
            in_batch, predicted = found[ms_name]
            place = np.searchsorted(in_batch, channel)
            squares += _sums_of_squares(
                is_used,
                sum(of_table[0, :, 0] for of_table in on_lattice),
                self._direct_sum(lattice, ms_name, i_time, channel, baselines),
                sum(of_table[i_time, baselines, place] for of_table in predicted),
                visibilities[ms_name][i_time, baselines, channel],
            )
        return squares[:, None]


def _add_channels(visibility, channels, predicted, processing_function_threads):
    """Add each of the arrays ``predicted [n_time, n_baseline, n_channel, n_correlation]`` to
    the ``channels`` of ``visibility``, in threads."""
    is_row = channels[-1] - channels[0] == channels.size - 1
    channels = slice(channels[0], channels[-1] + 1) if is_row else channels

    def add(times):
        for of_table in predicted:
            # With a slice this is a view, else a copy that is written back.
            visibility[times, :, channels] += of_table[times]

    for_row_blocks(
        add, (len(visibility), predicted[0][0].size), processing_function_threads
    )
