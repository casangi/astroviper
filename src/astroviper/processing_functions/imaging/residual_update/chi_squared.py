"""How well the sky model fits the data, and what happens to a channel whose fit gets worse.

:func:`~astroviper.processing_functions.imaging.residual_update.take_model_step.take_model_step`
judges a change of the sky model by the residual images. This is exact only if all samples
see a source with the same beam. With few antennas whose beams turn fast on the sky the
cycles can get worse, very slowly, and the images do not tell. Chi squared, the weighted sum
of the squared residual visibilities, does.

There are two of these sums. That with the weights of the data is for the record: it can be
compared with the noise. The rule here takes the one with the imaging weights, because the
images have these weights, too: it is what a model update makes smaller. With natural weights
both are the same.

A continuum image has one sky model for all its channels, so here it is one channel, with
their chi squared together. Its sky model is a list of pixels, for which there are the
functions with ``taylor_sky`` in their names. The rule is the same.
"""

import numpy as np
import toolviper.utils.logger as logger

from astroviper.processing_functions.coordinates.observation_geometry import (
    baseline_antennas,
)
from astroviper.processing_functions.imaging.residual_update.sky_model_pixels import (
    NO_FLUX,
)
from astroviper.processing_functions.imaging.residual_update.take_model_step import (
    image_planes,
    squares_after_part,
)
from astroviper.processing_functions.imaging.utils.cycle_control import (
    IMAGING_DIVERGENCE,
    IMAGING_ENTROPY,
    IMAGING_THRESHOLD,
    IMAGING_ZERO_MASK,
    go_on_with_one_level,
)
from astroviper.processing_functions.imaging.utils.frequency_mapping import (
    get_frequency_map,
)
from astroviper.processing_functions.imaging.weight_statistics import valid_sample_mask
from astroviper.processing_functions.visibility_prediction.point_source_list import (
    has_point_source_list,
    point_sources_of_channel,
    set_point_sources_of_channel,
)
from astroviper.utils.data_group_tools import set_data_group_roles_xds

# Samples for which the sums are made at once: 30 MB of temporary arrays.
_BLOCK_SAMPLES = 1 << 20

# Chi squared has grown if it is larger by more than this part of its value,
_SMALLEST_GROWTH = 1e-6
# and larger than this part of its value without a sky model. Below that it is rounding.
_ROUNDING = 1e-12
# After so many model updates one after the other in which it has grown a channel gets its
# best sky model back.
_N_GROWN = 2
# The stop codes of a plane that has reached what it was cleaned for.
_REACHED = (IMAGING_ZERO_MASK, IMAGING_THRESHOLD, IMAGING_ENTROPY)

# The channel ``(time, frequency)`` that a continuum image is.
_CONTINUUM_CHANNEL = (0, 0)

# The roles of the sums of :func:`add_chi_squared` and their variables.
SUMS_OF_SQUARES = {
    "chi_squared": "CHI_SQUARED",
    "chi_squared_imaging": "CHI_SQUARED_IMAGING",
    "n_valid": "N_VALID",
}


def valid_samples_in_blocks(ms_xdt, ms_data_group_name):
    """Tell which samples of a Measurement Set enter the image, block after block.

    These are the samples of
    :func:`~astroviper.processing_functions.imaging.weight_statistics.valid_sample_mask`
    without autocorrelations.

    Parameters
    ----------
    ms_xdt : xarray.DataTree
    ms_data_group_name : str
        Data group with the roles ``weight``, ``weight_imaging`` and ``flag``.

    Yields
    ------
    times : slice
        The integrations of the block.
    valid : numpy.ndarray of bool, [n_time, n_baseline, n_frequency, n_polarization]
    """
    data_group = ms_xdt.attrs["data_groups"][ms_data_group_name]
    samples = [
        ms_xdt[data_group[role]]
        .transpose("time", "baseline_id", "frequency", "polarization")
        .values
        for role in ("weight", "weight_imaging", "flag")
    ]
    antenna1, antenna2 = baseline_antennas(ms_xdt)
    is_cross = (antenna1 != antenna2)[:, None, None]
    n_time = max(1, _BLOCK_SAMPLES // max(1, samples[0][0].size))
    for start in range(0, len(samples[0]), n_time):
        times = slice(start, start + n_time)
        yield times, is_cross & valid_sample_mask(*(part[times] for part in samples))


def add_chi_squared(
    ps_xdt, img_xds, ms_data_group_in_name, image_data_group_out_name="residual"
):
    """Write into an image how well its sky model fits the data, for each channel.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with residual visibilities.
    img_xds : xarray.Dataset
        Image with one time. Changed in place: the data group gets ``CHI_SQUARED`` in the
        role ``chi_squared``, the sum of ``WEIGHT`` times the squared absolute value of the
        residual visibility; ``CHI_SQUARED_IMAGING`` in the role ``chi_squared_imaging``,
        the same with ``WEIGHT_IMAGING``; and ``N_VALID`` in the role ``n_valid``, the
        number of the samples in these sums. These are all samples that enter the image,
        each correlation counts as one. All are ``(time, frequency)`` and float64. If the
        weights are 1 / sigma^2 of the real and of the imaginary part, noise alone has a
        chi squared of 2 ``n_valid``.
    ms_data_group_in_name : str
        Data group of the Measurement Sets with the residual visibilities as
        ``correlated_data``: before the first model update that of the data.
    image_data_group_out_name : str, optional
    """
    sums = {role: np.zeros(img_xds.sizes["frequency"]) for role in SUMS_OF_SQUARES}
    of_weights, of_imaging_weights, n_valid = sums.values()
    for ms_xdt in ps_xdt.values():
        data_group = ms_xdt.attrs["data_groups"][ms_data_group_in_name]
        visibility, weight, weight_imaging = (
            ms_xdt[data_group[role]]
            .transpose("time", "baseline_id", "frequency", "polarization")
            .values
            for role in ("correlated_data", "weight", "weight_imaging")
        )
        image_channel = get_frequency_map(img_xds, ms_xdt)
        for times, valid in valid_samples_in_blocks(ms_xdt, ms_data_group_in_name):
            squared = np.square(visibility[times].real, dtype=np.float64)
            squared += np.square(visibility[times].imag, dtype=np.float64)
            for total, weights in (
                (of_weights, weight),
                (of_imaging_weights, weight_imaging),
            ):
                weighted = squared * weights[times]
                of_channels = np.sum(weighted, axis=(0, 1, 3), where=valid)
                np.add.at(total, image_channel, of_channels)
            np.add.at(n_valid, image_channel, np.sum(valid, axis=(0, 1, 3)))
    for role, values in sums.items():
        img_xds[SUMS_OF_SQUARES[role]] = (("time", "frequency"), values[None])
    set_data_group_roles_xds(img_xds, image_data_group_out_name, SUMS_OF_SQUARES)


def chi_squared_excess(
    img_xds,
    history,
    part,
    slopes,
    normalization_xds,
    image_data_group_residual_name="residual",
):
    """How much larger chi squared of an image is than that of its sky model.

    After a change of the sky model that was shortened, the residual visibilities are still
    those of the whole change. Chi squared with the imaging weights is estimated for the part
    that is left, from its values before the change and after the whole one and from the
    residual images
    (:func:`~astroviper.processing_functions.imaging.residual_update.take_model_step.squares_after_part`).
    The one with the weights of the data is estimated to be as many times smaller.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image after :func:`add_chi_squared`, or continuum image after a residual update.
    history : dict
        From :func:`remember_best_model` or :func:`remember_best_taylor_sky` after the last
        residual update: chi squared before the change.
    part, slopes : numpy.ndarray
        ``[n_time, n_frequency, n_polarization]`` and ``[2, ...]``, from
        :func:`~astroviper.processing_functions.imaging.residual_update.take_model_step.take_model_step`
        or, with one frequency, from
        :func:`~astroviper.processing_functions.imaging.residual_update.take_model_step.take_taylor_model_step`.
    normalization_xds : xarray.Dataset
        With ``WEIGHT_AT_BEST_PLACE``, which makes slopes of chi squared out of those in the
        images: from
        :func:`~astroviper.processing_functions.imaging.normalization.weight_matrix.make_normalization`
        or
        :func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.make_taylor_normalization`.
    image_data_group_residual_name : str, optional

    Returns
    -------
    of_imaging_weights, of_weights : numpy.ndarray, [n_time, n_frequency]
        For :func:`remember_best_model` and for the record. Both are 0 where the whole
        change was kept.
    """
    data_group = img_xds.attrs["data_groups"][image_data_group_residual_name]
    of_weights, of_imaging_weights = (
        img_xds[data_group[role]] for role in ("chi_squared", "chi_squared_imaging")
    )
    if "image_channel" in of_weights.dims:
        of_weights, of_imaging_weights = (
            values.sum("image_channel").expand_dims("frequency", axis=1)
            for values in (of_weights, of_imaging_weights)
        )
    of_weights, of_imaging_weights = of_weights.values, of_imaging_weights.values
    weight = normalization_xds.WEIGHT_AT_BEST_PLACE.values
    excess = np.zeros((2, *of_weights.shape))
    for channel, after in np.ndenumerate(of_imaging_weights):
        if np.all(part[channel] == 1.0):
            continue
        squares = squares_after_part(
            history[channel]["last"],
            after,
            part[channel],
            slopes[:, *channel] * weight[channel],
        )
        excess[:, *channel] = after - squares
        excess[1, *channel] *= of_weights[channel] / after
    return excess


def remember_best_model(
    img_xds,
    history,
    n_model_updates,
    chi_squared_excess,
    model_pixels,
    previous=None,
    image_data_group_model_name="model",
    image_data_group_residual_name="residual",
):
    """Keep the best sky model of each channel, and count how often its fit got worse.

    To be called after each residual update, when
    :func:`~astroviper.processing_functions.imaging.residual_update.take_model_step.take_model_step`
    has judged the last change of the sky model. The best sky model of a channel is the one
    with the smallest chi squared, with the imaging weights. All polarizations of a channel
    belong together here, because each correlation sees all of them.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image after :func:`add_chi_squared`.
    history : dict
        Empty before the first residual update. Changed in place: what this module keeps
        of each channel ``(time, frequency)``. This has the best sky model, as the pixels
        with flux of each polarization, and its listed point sources.
    n_model_updates : int
        The number of model updates until now.
    chi_squared_excess : numpy.ndarray, [n_time, n_frequency]
        The first array of :func:`chi_squared_excess`: 0 but after a change that was
        shortened.
    model_pixels : dict
        The sky model, from
        :func:`~astroviper.processing_functions.imaging.residual_update.sky_model_pixels.find_model_pixels`;
        empty before the first model update.
    previous : dict, optional
        From
        :func:`~astroviper.processing_functions.imaging.residual_update.take_model_step.remember_model_step`
        before the last model update. ``None`` if there was no model update since the last
        call: a residual update of the same sky model makes chi squared exact.
    image_data_group_model_name, image_data_group_residual_name : str, optional
    """
    data_group = img_xds.attrs["data_groups"][image_data_group_residual_name]
    name = data_group["chi_squared_imaging"]
    for channel, value in np.ndenumerate(img_xds[name].values - chi_squared_excess):
        kept = history.setdefault(channel, _new_channel(value, n_model_updates))
        if kept["stop_code"] is not None:
            continue
        model = [
            model_pixels.get((*channel, polarization), NO_FLUX)
            for polarization in range(img_xds.sizes["polarization"])
        ]
        point_sources = point_sources_of_channel(
            img_xds, channel, image_data_group_model_name
        )
        changed = previous is not None and _has_changed(
            model, point_sources, previous, channel
        )
        _follow_channel(kept, value, n_model_updates, model, changed, point_sources)


def remember_best_taylor_sky(
    img_xds,
    sky_xds,
    history,
    n_model_updates,
    chi_squared_excess,
    has_changed=False,
    image_data_group_residual_name="residual",
):
    """:func:`remember_best_model` for the sky model of a continuum image.

    To be called after each residual update, when
    :func:`~astroviper.processing_functions.imaging.residual_update.take_model_step.take_taylor_model_step`
    has judged the last change of the sky model.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image after a residual update. The data group has ``CHI_SQUARED_IMAGING``
        ``(time, image_channel)`` in the role ``chi_squared_imaging``.
    sky_xds : xarray.Dataset or None
        The sky model as a list of pixels
        (:func:`~astroviper.processing_functions.imaging.residual_update.predict_taylor_sky.make_sky_xds`);
        ``None`` for none.
    history : dict
        Empty before the first residual update. Changed in place, as by
        :func:`remember_best_model`. It keeps ``sky_xds`` itself, not a copy.
    n_model_updates : int
        The number of model updates until now.
    chi_squared_excess : float
        The number in the first array of :func:`chi_squared_excess`.
    has_changed : bool, optional
        Whether ``sky_xds`` is another one than in the last call, after a model update.
    image_data_group_residual_name : str, optional
    """
    data_group = img_xds.attrs["data_groups"][image_data_group_residual_name]
    value = float(img_xds[data_group["chi_squared_imaging"]].sum()) - chi_squared_excess
    kept = history.setdefault(_CONTINUUM_CHANNEL, _new_channel(value, n_model_updates))
    if kept["stop_code"] is None:
        _follow_channel(kept, value, n_model_updates, sky_xds, has_changed)


def return_to_best_model(
    img_xds,
    history,
    model_pixels,
    stop_codes=None,
    has_two_levels=False,
    image_data_group_model_name="model",
):
    """Give a channel its best sky model back when chi squared grows, or when a run ends.

    To be called after :func:`remember_best_model`. A channel in which chi squared has grown
    in two residual updates one after the other gets its best sky model back. If its model
    updates had two levels until then, they went deeper than the point spread function is
    right for all sources: it goes on with one level, and stops when chi squared grows twice
    again. A channel also gets its best sky model back at the end of a run if its last one is
    not the best, but only if a limit or a model update without progress has ended one of its
    planes. If all of them have reached their threshold, their highest entropy or an empty
    mask, the last sky model stays.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image with a sky model if there was a model update. Changed in place: the sky model
        of a channel that gets its best one back, with the point sources that its list had
        then.
    history : dict
        From :func:`remember_best_model`. Changed in place: why a channel got its best sky
        model back.
    model_pixels : dict
        The one that :func:`remember_best_model` got. Changed in place with the sky model.
    stop_codes : numpy.ndarray of int, [n_time, n_frequency, n_polarization], optional
        At the end of a run, when chi squared is exact: the stop code of each plane
        (:func:`~astroviper.processing_functions.imaging.utils.cycle_control.check_convergence`).
    has_two_levels : bool, optional
        Whether the run cleans known point sources deeper than the rest
        (``refinement_fraction``).
    image_data_group_model_name : str, optional

    Returns
    -------
    bool
        Whether a channel got its best sky model back. Its residual image belongs to the one
        before, so another residual update must follow. :func:`record_best_model` stops the
        channel or takes its second level away.
    """
    channels = _channels_that_return(history, stop_codes, has_two_levels)
    for channel in channels:
        kept = history[channel]
        data_group = img_xds.attrs["data_groups"][image_data_group_model_name]
        planes = image_planes(img_xds, data_group)[channel]
        planes[...] = 0.0
        for polarization, pixels in enumerate(kept["model"]):
            pixels.write(planes[polarization])
            model_pixels[*channel, polarization] = pixels
        if has_point_source_list(img_xds, image_data_group_model_name):
            set_point_sources_of_channel(
                img_xds,
                channel,
                kept["point_sources"],
                image_data_group_model_name,
            )
    return len(channels) > 0


def return_to_best_taylor_sky(sky_xds, history, stop_codes=None, has_two_levels=False):
    """:func:`return_to_best_model` for the sky model of a continuum image.

    A warning says so if the imaging cycles end with the best sky model for this reason.

    Parameters
    ----------
    sky_xds : xarray.Dataset or None
        The sky model.
    history : dict
        From :func:`remember_best_taylor_sky`. Changed in place.
    stop_codes : numpy.ndarray of int, [1, 1, n_polarization], optional
        At the end of a run, when chi squared is exact: the stop code of each plane.
    has_two_levels : bool, optional
        Whether the run cleans known point sources deeper than the rest.

    Returns
    -------
    sky_xds : xarray.Dataset or None
        The sky model to go on with: the best one if it has to come back.
    has_returned : bool
        Whether it is the best one. The residual image does not belong to it then, so another
        residual update must follow.
    """
    returned = bool(_channels_that_return(history, stop_codes, has_two_levels))
    kept = history[_CONTINUUM_CHANNEL]
    # A return before another level is provisional. Only at the final stop
    # test do we know whether a model update at that level replaced it.
    if (returned and kept["stop_code"] is not None) or (
        stop_codes is not None and kept["stop_code"] is None
    ):
        warning = warning_of_best_taylor_sky(history)
        if warning is not None:
            logger.warning(warning)
    return (kept["model"], True) if returned else (sky_xds, False)


def warning_of_best_taylor_sky(history):
    """What the user should know if the imaging cycles end with an earlier sky model.

    Parameters
    ----------
    history : dict
        As :func:`return_to_best_taylor_sky` leaves it.

    Returns
    -------
    str or None
        ``None`` if they do not.
    """
    kept = history[_CONTINUUM_CHANNEL]
    last, after = kept["last"], kept["n_last"]
    if kept["stop_code"] is None:
        after = kept["one_level_after"]
        if after is None or kept["n_last"] >= after:
            return None
        last = kept["chi_squared_before_return"]
    return (
        f"The imaging cycles end with the sky model of {kept['n_best']} model updates, "
        f"because the residual visibilities got larger after that: their chi squared, "
        f"with the imaging weights, was {kept['smallest']:.6g} then, and is "
        f"{last:.6g} after {after}."
    )


def _new_channel(chi_squared, n_model_updates):
    """What ``history`` has of a channel at its first residual update."""
    return {
        "start": chi_squared,
        "last": chi_squared,
        "n_last": n_model_updates,
        "smallest": np.inf,
        "n_best": None,
        "n_grown": 0,
        "one_level_after": None,
        "stop_code": None,
    }


def _follow_channel(
    kept, chi_squared, n_model_updates, model, has_changed, point_sources=None
):
    """Compare chi squared of a residual update with the last and the smallest one of the
    channel, and keep its sky model if it is the best one. ``has_changed``: a model update
    has made another sky model of it."""
    if has_changed:
        has_grown = _is_larger(chi_squared, kept["last"], kept["start"])
        kept["n_grown"] = kept["n_grown"] + 1 if has_grown else 0
        kept["n_last"] = n_model_updates
    kept["last"] = chi_squared
    # The value of the best sky model can become exact.
    if chi_squared < kept["smallest"] or kept["n_best"] == kept["n_last"]:
        kept.update(smallest=chi_squared, n_best=kept["n_last"], model=model)
        if point_sources is not None:
            kept["point_sources"] = point_sources


def _channels_that_return(history, stop_codes, has_two_levels):
    """The channels that have to get their best sky model back. ``history`` is changed: each
    of them stops with a code, or goes on with one level."""
    channels = []
    for channel, kept in history.items():
        if kept["stop_code"] is not None:
            continue
        codes = []
        if stop_codes is None:
            if kept["n_grown"] == _N_GROWN:
                codes = [IMAGING_DIVERGENCE]
        elif _is_larger(kept["last"], kept["smallest"], kept["start"]):
            codes = [int(c) for c in stop_codes[channel] if c not in _REACHED]
        if codes:
            channels.append(channel)
            if (
                has_two_levels
                and stop_codes is None
                and kept["one_level_after"] is None
            ):
                kept.update(
                    one_level_after=kept["n_last"],
                    chi_squared_before_return=kept["last"],
                    n_grown=0,
                )
                kept.update(last=kept["smallest"], n_last=kept["n_best"])
            else:
                kept["stop_code"] = max(codes)
    return channels


def _is_larger(value, other, start):
    """Whether chi squared is larger than another one by more than rounding. ``start`` is
    the one without a sky model."""
    return value > max((1.0 + _SMALLEST_GROWTH) * other, _ROUNDING * start)


def _has_changed(model, point_sources, previous, channel):
    """Whether the sky model of a channel has other pixels, values or listed point sources
    than before."""
    return any(
        not plane.is_same(previous["model"][*channel, polarization])
        for polarization, plane in enumerate(model)
    ) or not all(map(np.array_equal, point_sources, previous["point_sources"][channel]))


def record_best_model(cycle_control_state, imaging_dict, history):
    """Stop the channels that got their best sky model back, or let them go on with one level.

    Parameters
    ----------
    cycle_control_state : dict
        Cycle control state with the arrays of its planes. Changed in place: the planes of
        these channels are stopped (``stop_code_of_channel``), as diverged if chi squared has
        grown twice, and else with the stop code that had ended the channel. The others go on
        (:func:`~astroviper.processing_functions.imaging.utils.cycle_control.go_on_with_one_level`).
    imaging_dict : dict
        Statistics of the residual images. Changed in place: the planes of a channel that
        has its best sky model back get ``n_model_updates_kept``, after how many model
        updates it had this model. A channel that goes on has this number until its sky
        model changes again, and from then on only ``one_level_after``, the number of its
        model updates with two levels.
    history : dict
        From :func:`remember_best_model` and :func:`return_to_best_model`, or from the two
        functions for a continuum image.
    """
    for key, fields in imaging_dict.items():
        kept = history[key.time, key.chan]
        if kept["one_level_after"] is not None:
            fields["one_level_after"] = kept["one_level_after"]
            if not cycle_control_state["has_one_level"][key.time, key.chan].all():
                go_on_with_one_level(cycle_control_state, key.time, key.chan)
            if kept["n_last"] < kept["one_level_after"]:
                fields["n_model_updates_kept"] = kept["n_last"]
        if kept["stop_code"] is not None:
            stop_codes = cycle_control_state["stop_code_of_channel"]
            stop_codes[key.time, key.chan] = kept["stop_code"]
            fields["n_model_updates_kept"] = kept["n_best"]
