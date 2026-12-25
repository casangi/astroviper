"""How well the sky model fits the data, and the end of a channel whose fit gets worse.

:func:`~astroviper.processing_functions.imaging.residual_update.take_model_step.take_model_step`
judges a change of the sky model by the residual images. This is exact only if all samples
see a source with the same beam. With few antennas whose beams turn fast on the sky the
cycles can get worse, very slowly, and the images do not tell. Chi squared, the weighted sum
of the squared residual visibilities, does.
"""

import numpy as np

from astroviper.processing_functions.coordinates.observation_geometry import (
    baseline_antennas,
)
from astroviper.processing_functions.imaging.residual_update.take_model_step import (
    image_planes,
)
from astroviper.processing_functions.imaging.utils.frequency_mapping import (
    get_frequency_map,
)
from astroviper.processing_functions.imaging.weight_statistics import valid_sample_mask

# Samples for which the sum is made at once: 30 MB of temporary arrays.
_BLOCK_SAMPLES = 1 << 20

# Chi squared has grown if it is larger by more than this part of its value,
_SMALLEST_GROWTH = 1e-6
# and larger than this part of its value without a sky model. Below that it is rounding.
_ROUNDING = 1e-12
# After so many residual updates one after the other in which it has grown a channel stops.
_N_GROWN = 2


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
        residual visibility, and ``N_VALID`` in the role ``n_valid``, the number of the
        samples in this sum. These are all samples that enter the image, each correlation
        counts as one. Both are ``(time, frequency)`` and float64. If the weights are 1 /
        sigma^2 of the real and of the imaginary part, noise alone has a chi squared of 2
        ``n_valid``.
    ms_data_group_in_name : str
        Data group of the Measurement Sets with the residual visibilities as
        ``correlated_data``: before the first model update that of the data.
    image_data_group_out_name : str, optional
    """
    n_channel = img_xds.sizes["frequency"]
    chi_squared, n_valid = np.zeros((2, n_channel))
    for ms_xdt in ps_xdt.values():
        data_group = ms_xdt.attrs["data_groups"][ms_data_group_in_name]
        visibility, weight, weight_imaging, flag = (
            ms_xdt[data_group[role]]
            .transpose("time", "baseline_id", "frequency", "polarization")
            .values
            for role in ("correlated_data", "weight", "weight_imaging", "flag")
        )
        antenna1, antenna2 = baseline_antennas(ms_xdt)
        is_cross = (antenna1 != antenna2)[:, None, None]
        image_channel = get_frequency_map(img_xds, ms_xdt)
        n_time = max(1, _BLOCK_SAMPLES // max(1, visibility[0].size))
        for start in range(0, len(visibility), n_time):
            times = slice(start, start + n_time)
            valid = is_cross & valid_sample_mask(
                weight[times], weight_imaging[times], flag[times]
            )
            squared = np.square(visibility[times].real, dtype=np.float64)
            squared += np.square(visibility[times].imag, dtype=np.float64)
            squared *= weight[times]
            of_channels = np.sum(squared, axis=(0, 1, 3), where=valid)
            np.add.at(chi_squared, image_channel, of_channels)
            np.add.at(n_valid, image_channel, np.sum(valid, axis=(0, 1, 3)))
    data_group = img_xds.attrs["data_groups"][image_data_group_out_name]
    for role, values in (("chi_squared", chi_squared), ("n_valid", n_valid)):
        img_xds[role.upper()] = (("time", "frequency"), values[None])
        data_group[role] = role.upper()


def return_to_best_model(
    img_xds,
    history,
    is_exact,
    n_model_updates,
    image_data_group_model_name="model",
    image_data_group_residual_name="residual",
):
    """Give a channel its best sky model back when chi squared grows.

    To be called after each residual update, when
    :func:`~astroviper.processing_functions.imaging.residual_update.take_model_step.take_model_step`
    has judged the last change. A channel in which chi squared has grown in two residual
    updates one after the other gets the sky model back with which it was smallest. All
    polarizations of a channel belong together here, because each correlation sees all of
    them.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image after :func:`add_chi_squared` and, if there was a model update, with a sky
        model. Changed in place: the sky model of a channel that gets its best one back.
    history : dict
        Empty before the first residual update. Changed in place: what this function keeps
        of each channel ``(time, frequency)``. This has the best sky model, as the pixels
        that are not zero and their values.
    is_exact : numpy.ndarray of bool, [n_time, n_frequency]
        Whether chi squared is that of the sky model in the image. It is not after a change
        that was shortened, because the visibilities are those of the whole change. Such a
        residual update does not count.
    n_model_updates : int
        The number of model updates until now.
    image_data_group_model_name, image_data_group_residual_name : str, optional

    Returns
    -------
    bool
        Whether a channel got its best sky model back. Its residual image belongs to the one
        before, so another residual update must follow. :func:`record_best_model` stops the
        channel.
    """
    data_groups = img_xds.attrs["data_groups"]
    models = None
    if image_data_group_model_name in data_groups:
        models = image_planes(img_xds, data_groups[image_data_group_model_name])
    name = data_groups[image_data_group_residual_name]["chi_squared"]
    has_returned = False
    for channel, value in np.ndenumerate(img_xds[name].values):
        kept = history.get(channel)
        if kept is None:
            kept = history[channel] = {
                "start": value,
                "last": np.inf,
                "smallest": np.inf,
                "n_grown": 0,
                "is_stopped": False,
            }
        # The value stays the same when the sky model does.
        if kept["is_stopped"] or not is_exact[channel] or value == kept["last"]:
            continue
        has_grown = value > max(
            (1.0 + _SMALLEST_GROWTH) * kept["last"], _ROUNDING * kept["start"]
        )
        kept["n_grown"] = kept["n_grown"] + 1 if has_grown else 0
        kept["last"] = value
        if value < kept["smallest"]:
            kept["smallest"] = value
            kept["n_model_updates"] = n_model_updates
            kept["model"] = {
                polarization: _pixels_and_values(plane)
                for polarization, plane in enumerate(
                    [] if models is None else models[channel]
                )
            }
        elif kept["n_grown"] == _N_GROWN:
            models[channel] = 0.0
            for polarization, (pixels, values) in kept["model"].items():
                models[channel][polarization].flat[pixels] = values
            kept["is_stopped"] = has_returned = True
    return has_returned


def _pixels_and_values(plane):
    """The pixels of a sky model that are not zero, in the flat plane, and their values."""
    pixels = np.flatnonzero(plane)
    return pixels, plane.flat[pixels]


def record_best_model(cycle_control_state, imaging_dict, history):
    """Stop the channels that got their best sky model back, and record which one it is.

    Parameters
    ----------
    cycle_control_state : dict
        Cycle control state with the arrays of its planes. Changed in place: the planes of
        these channels are stopped as diverged.
    imaging_dict : dict
        Statistics of the residual images. Changed in place: the planes of these channels
        get ``n_model_updates_kept``, the number of the model updates that are in their sky
        model.
    history : dict
        From :func:`return_to_best_model`.
    """
    for key, fields in imaging_dict.items():
        kept = history[key.time, key.chan]
        if kept["is_stopped"]:
            cycle_control_state["divergence_stopped"][key.time, key.chan] = True
            fields["n_model_updates_kept"] = kept["n_model_updates"]
