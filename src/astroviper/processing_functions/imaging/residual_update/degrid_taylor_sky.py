"""The faint pixels of a sky model with Taylor terms through a degridder.

:func:`~astroviper.processing_functions.imaging.residual_update.predict_taylor_sky.predict_taylor_sky`
gives the pixels to these functions that do not go through the direct sum. They work as those
of :mod:`~astroviper.processing_functions.imaging.residual_update.degrid_sky_model`, with two
differences:

- The sky has another flux density in each channel of the data. So the images of the four
  correlations and their FFTs are made for one channel after the other.
- The tables of the beams are made for a few channels of the data
  (:func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term.groups_of_tables`).
  A channel between two of them, ``nu_1 < nu < nu_2``, takes both::

      V(nu) = (1 - a) V_1(nu) + a V_2(nu)        a = (nu - nu_1) / (nu_2 - nu_1)

  The gridder makes the beams of a table narrower or wider by the ratio of the two
  frequencies, so ``V_1`` and ``V_2`` differ only where the beams change in another way.

The error of the degridder is measured for the channel of the data that is farthest from its
tables.
"""

import time
from typing import NamedTuple

import numpy as np
import toolviper.utils.logger as logger
import xarray as xr

from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
    select_transform_matrix,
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
from astroviper.processing_functions.visibility_prediction.image_point_sources import (
    STOKES,
)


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
        planes = np.zeros((1, 1, len(STOKES), sky.l.size, sky.m.size), np.complex64)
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
            tables, factors, _ = tables_beside(group, self.frequency[numbers])
            for number, table, factor in zip(
                numbers.tolist(), tables, factors, strict=True
            ):
                start = time.time()
                of_tables = table[factor > 0.0], factor[factor > 0.0]
                channels = self._channels_at(self.frequency[number])
                # The channel is there once for each table.
                parts, *_ = self._select(
                    {
                        ms_name: np.repeat(channel, of_tables[0].size)
                        for ms_name, channel in channels.items()
                    }
                )
                self._set_planes(planes, sky, self.frequency[number])
                predicted = self._sum_over_tables(
                    parts, sky, gcf_xds, planes, of_tables
                )
                for ms_name, visibility in predicted.items():
                    visibilities[ms_name][:, :, channels[ms_name]] += visibility
                self.timing["T_degridder"] += time.time() - start
                if number == to_measure:
                    start = time.time()
                    squares = self._squares_of_channel(
                        visibilities, sky, number, parts, gcf_xds, of_tables, predicted
                    )
                    self.timing["T_degridder_error"] += time.time() - start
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

    def _set_planes(self, planes, sky, frequency):
        """Give the pixels of ``sky`` in the images of the four correlations the flux density
        that they have at a frequency."""
        matrix, _, _ = select_transform_matrix(frozenset(STOKES), self.basis)
        flux = sky.at(frequency)
        for plane, of_correlation in zip(planes[0, 0], matrix, strict=True):
            plane[sky.l_index, sky.m_index] = flux @ of_correlation

    def _sum_over_tables(self, parts, sky_model, gcf_xds, planes, tables):
        """``{ms_name: [n_time, n_baseline, 1, n_correlation]}``, the visibilities of
        ``planes``, with the pixels of ``sky_model``, for parts of the data in which one
        channel is there once for each of the ``tables``, their numbers and their factors."""
        image = xr.Dataset(
            coords={
                "frequency": gcf_xds.frequency.values,
                "l": sky_model.l,
                "m": sky_model.m,
            }
        )
        numbers, factors = (dict.fromkeys(parts, values) for values in tables)
        found = self._degrid(parts, image, gcf_xds, planes, (numbers, factors))
        return {
            ms_name: visibility.sum(axis=2, keepdims=True)
            for ms_name, visibility in found.items()
        }

    def _squares_of_channel(
        self, visibilities, sky, number, parts, gcf_xds, tables, predicted
    ):
        """``[4, 1]``, sums of the squares over a part of the data of a channel: of the error
        of the degridder, of the direct sum, of the pixels of ``sky``, whose visibilities are
        ``predicted``, and of all pixels. The first two are for the flux of the pixels on a
        lattice."""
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
        channels = {
            ms_name: channel
            for ms_name, channel in self._channels_at(self.frequency[number]).items()
            if channel.size
        }
        squares = np.zeros(4)
        for ms_name, i_time, _, baselines, is_used in self._samples(
            channels, {ms_name: np.zeros(1) for ms_name in channels}
        ):
            part = self._part_of_ms(
                parts[ms_name], time=[i_time], baseline_id=baselines
            )
            found = self._sum_over_tables(
                {ms_name: part}, lattice, gcf_xds, planes, tables
            )
            channel = channels[ms_name][0]
            squares += _sums_of_squares(
                is_used,
                found[ms_name][0, :, 0],
                self._direct_sum(lattice, ms_name, i_time, channel, baselines),
                predicted[ms_name][i_time, baselines, 0],
                visibilities[ms_name][i_time, baselines, channel],
            )
        return squares[:, None]
