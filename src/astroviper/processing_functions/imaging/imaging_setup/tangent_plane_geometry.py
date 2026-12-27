"""Geometry of a mosaic on the tangent plane that all of its pointings share.

A gridder that images several phase centres at once needs the baselines, the directions in
which the antennas point and their axes in the frame ``(l, m, n)`` of the tangent point,
which is ``l = m = 0`` of the image.
"""

import numpy as np
import xarray as xr

from astroviper.processing_functions.coordinates.coordinate_transforms import (
    direction_offset,
    meridian_convergence,
    tangent_plane_uvw,
)
from astroviper.processing_functions.coordinates.observation_geometry import (
    baseline_antennas,
)
from astroviper.processing_functions.imaging.utils.frequency_mapping import (
    get_frequency_map,
)
from astroviper.processing_functions.imaging.weight_statistics import used_sample_mask
from astroviper.processing_functions.visibility_prediction.image_point_sources import (
    image_reference_direction,
)
from astroviper.utils.data_group_tools import (
    create_data_groups_in_and_out,
    modify_data_groups_xds,
)

# The data group that the imagers of a mosaic make from that of the user, and grid.
MOSAIC_DATA_GROUP = "tangent_plane"


def add_mosaic_data_group(
    ps_xdt,
    img_xds,
    reaches_image,
    ms_data_group_in_name="corrected",
    ms_data_group_out_name=MOSAIC_DATA_GROUP,
):
    """Give the Measurement Sets of a mosaic the data group that its imager grids.

    :func:`add_tangent_plane_data_group` makes it. The integrations whose beams do not reach
    the image in a channel lose their weight there.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with ``observation_geometry_xds``. Changed in
        place: the new data group, and the variable of its weights, which it shares with the
        input group, if a weight is lost.
    img_xds : xarray.Dataset
        Image with a reference direction, the tangent point.
    reaches_image : dict of xarray.DataArray, [time, image_frequency] bool
        From
        :func:`~astroviper.processing_functions.imaging.config_check.mosaic.find_times_that_reach_image`
        for the same data and the same image.
    ms_data_group_in_name : str, optional
        Data group with the baselines about the phase centre of each time.
    ms_data_group_out_name : str, optional
        The new data group.

    Raises
    ------
    KeyError, ValueError
        As for :func:`add_tangent_plane_data_group`. Then nothing is changed.
    """
    add_tangent_plane_data_group(
        ps_xdt, img_xds, ms_data_group_in_name, ms_data_group_out_name
    )
    for ms_name, reaches in reaches_image.items():
        if not reaches.all():
            ms_xdt = ps_xdt[ms_name]
            data_group = ms_xdt.attrs["data_groups"][ms_data_group_out_name]
            weight = ms_xdt[data_group["weight"]]
            is_used = reaches.values[:, get_frequency_map(img_xds, ms_xdt)]
            ms_xdt[weight.name] = weight.where(
                xr.DataArray(is_used, dims=("time", "frequency"))
            )


def is_on_tangent_plane(ps_xdt, ms_data_group_name):
    """Whether a data group has the baselines about the tangent point, as the one that
    :func:`add_tangent_plane_data_group` makes: only that has the role
    ``uvw_phase_center``.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}``.
    ms_data_group_name : str

    Returns
    -------
    bool
    """
    return all(
        "uvw_phase_center" in ms_xdt.attrs["data_groups"][ms_data_group_name]
        for ms_xdt in ps_xdt.values()
    )


def has_several_phase_centers(ps_xdt):
    """Whether the integrations have more than one phase centre.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with ``observation_geometry_xds``.

    Returns
    -------
    bool
    """
    phase_center = np.concatenate(
        [
            ms_xdt["observation_geometry_xds"].PHASE_CENTER_RA_DEC.values
            for ms_xdt in ps_xdt.values()
        ]
    )
    return bool((phase_center != phase_center[0]).any())


def add_tangent_plane_data_group(
    ps_xdt,
    img_xds,
    ms_data_group_in_name="corrected",
    ms_data_group_out_name=MOSAIC_DATA_GROUP,
):
    """Give the Measurement Sets of a mosaic a data group with baselines for one image.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with ``observation_geometry_xds``
        (:func:`~astroviper.processing_functions.coordinates.observation_geometry.add_observation_geometry`).
        Changed in place: each gets the variable ``UVW_TANGENT_PLANE``, from
        :func:`~astroviper.processing_functions.coordinates.coordinate_transforms.tangent_plane_uvw`,
        and the new data group. A group with this name is replaced.
    img_xds : xarray.Dataset
        Image with a reference direction, the tangent point.
    ms_data_group_in_name : str, optional
        Data group with the baselines about the phase centre of each time.
    ms_data_group_out_name : str, optional
        The new data group. Its role ``uvw`` is ``UVW_TANGENT_PLANE`` and its role
        ``uvw_phase_center`` the baselines of the input group: its ``uvw_phase_center``,
        if it has this role, such as the residual visibilities of a mosaic, else its
        ``uvw``. The other roles are those of the input group.

    Raises
    ------
    KeyError
        If a Measurement Set has no ``observation_geometry_xds``.
    ValueError
        If the image has no reference direction, or one in another frame than the
        directions of the observation. Then nothing is changed.
    """
    reference_direction, frame = _reference_direction(img_xds)
    for name, ms_xdt in ps_xdt.items():
        if "observation_geometry_xds" not in ms_xdt.children:
            raise KeyError(
                f"The Measurement Set {name!r} has no observation_geometry_xds."
            )
        geometry_frame = ms_xdt["observation_geometry_xds"].attrs["frame"]
        if geometry_frame != frame:
            raise ValueError(
                f"The image has directions in the frame {frame!r}, and the "
                f"observation_geometry_xds of {name!r} in {geometry_frame!r}."
            )
    for ms_xdt in ps_xdt.values():
        data_group_in = ms_xdt.attrs["data_groups"][ms_data_group_in_name]
        uvw_name = data_group_in.get("uvw_phase_center", data_group_in["uvw"])
        _, data_group_out = create_data_groups_in_and_out(
            ms_xdt,
            data_group_in_name=ms_data_group_in_name,
            data_group_out_name=ms_data_group_out_name,
            data_group_out_modified={
                "uvw": "UVW_TANGENT_PLANE",
                "uvw_phase_center": uvw_name,
            },
            overwrite=True,
        )
        uvw = ms_xdt[uvw_name].transpose("time", "baseline_id", ...)
        uvw_tangent_plane, _ = tangent_plane_uvw(
            uvw.values,
            ms_xdt["observation_geometry_xds"].PHASE_CENTER_RA_DEC.values,
            reference_direction,
        )
        ms_xdt["UVW_TANGENT_PLANE"] = uvw.copy(data=uvw_tangent_plane)
        modify_data_groups_xds(
            ms_xdt,
            data_group_out_name=ms_data_group_out_name,
            data_group_out=data_group_out,
            description="Baselines for an image that several phase centres share.",
        )


def add_tangent_plane_geometry(
    ps_xdt, img_xds, antenna_responses, ms_data_group_in_name=None
):
    """Keep phase centres, pointings and axes of the antennas on the tangent plane.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with ``antenna_xds``. Changed in place: each gets
        the sub-dataset ``tangent_plane_geometry_xds``, also if it has one.
    img_xds : xarray.Dataset
        Image with a reference direction, the tangent point, in the frame of the antenna
        responses.
    antenna_responses : dict
        ``{name: antenna response}`` from
        :func:`~astroviper.processing_functions.visibility_prediction.antenna_response.make_antenna_response`.
    ms_data_group_in_name : str, optional
        Data group that is imaged. An antenna that has no sample of it in the image
        (:func:`~astroviper.processing_functions.imaging.weight_statistics.used_sample_mask`)
        at a time gets no direction there, because it can point anywhere, for example
        while it is parked. ``None`` (default): all antennas have data at all times.

    Raises
    ------
    KeyError
        If ``antenna_responses`` does not have a Measurement Set of ``ps_xdt``.
    ValueError
        If the image has no reference direction, or if a phase centre or the pointing of an
        antenna with data is 90 degrees or more from it. Then nothing is changed.

    Notes
    -----
    The variables of ``tangent_plane_geometry_xds`` are float64, with the directions in
    direction cosines ``l`` (to the east) and ``m`` (to the north) at the tangent point:

    - ``PHASE_CENTER_LM[time, lm]``,
    - ``POINTING_LM[time, antenna_name, lm]``,
    - ``ANTENNA_AXES[time, antenna_name, antenna_axis, lm]``, the change of the azimuth and
      of the elevation, as angles on the sky, with ``l`` and ``m`` at the pointing,
    - ``RECEPTOR_ANGLE[time, antenna_name]``, rad: the angle of the receptors at the
      pointing from the axis ``m``, carried there along the great circle from the tangent
      point, through east,
    - ``CORRECTED_ANGLE[time, antenna_name]``, rad: their angle at the phase centre from
      north there, to which the data refer,

    and ``BEAM_MODEL_MAP[antenna_name]``. The attribute ``circular_receptors`` tells
    whether the receptors are R and L or X and Y. Without a direction ``POINTING_LM``,
    ``ANTENNA_AXES`` and ``RECEPTOR_ANGLE`` are NaN: the gridders leave out these antennas.
    """
    missing = [name for name in ps_xdt if name not in antenna_responses]
    if missing:
        raise KeyError(
            f"antenna_responses has no {missing}; it has {list(antenna_responses)}."
        )
    reference_direction, _ = _reference_direction(img_xds)
    geometry_xds = {
        name: _make_geometry_xds(
            antenna_responses[name],
            reference_direction,
            ms_xdt["antenna_xds"].antenna_name.values,
            name,
            True
            if ms_data_group_in_name is None
            else _antennas_with_data(ms_xdt, ms_data_group_in_name),
        )
        for name, ms_xdt in ps_xdt.items()
    }
    for name, xds in geometry_xds.items():
        ps_xdt[name]["tangent_plane_geometry_xds"] = xr.DataTree(xds)


def _reference_direction(img_xds):
    """``[2]`` right ascension and declination (rad) of ``l = m = 0``, and the frame."""
    reference = image_reference_direction(img_xds)
    if reference is None:
        raise ValueError(
            "img_xds must have a reference direction (coordinate_system_info)."
        )
    return reference


def _antennas_with_data(ms_xdt, ms_data_group_name):
    """``[n_time, n_antenna]`` bool, the antennas with a sample that enters the image."""
    is_used = used_sample_mask(ms_xdt, ms_data_group_name).any(axis=(2, 3))
    has_data = np.zeros(
        (len(is_used), ms_xdt["antenna_xds"].sizes["antenna_name"]), dtype=bool
    )
    for antennas in baseline_antennas(ms_xdt):
        np.logical_or.at(has_data, (slice(None), antennas), is_used)
    return has_data


def _make_geometry_xds(response, reference_direction, antenna_name, ms_name, has_data):
    """The dataset of :func:`add_tangent_plane_geometry` for the Measurement Set
    ``ms_name``, with a direction for the antennas with ``has_data``."""
    angle = response["parallactic_angle"]
    pointing_ra_dec = np.broadcast_to(response["pointing_ra_dec"], (*angle.shape, 2))
    has_data = np.broadcast_to(has_data, angle.shape)
    pointing_ra_dec = np.where(has_data[..., None], pointing_ra_dec, np.nan)
    phase_center_ra_dec = np.broadcast_to(
        response["phase_center_ra_dec"], (len(angle), 2)
    )
    phase_center = direction_offset(reference_direction, phase_center_ra_dec)
    pointing = direction_offset(reference_direction, pointing_ra_dec)
    for name, offset, ra_dec in (
        ("phase centre", phase_center, phase_center_ra_dec),
        ("pointing", pointing, pointing_ra_dec),
    ):
        # An antenna without a direction has NaN.
        too_far = np.argwhere(offset[..., 2] <= -1.0)
        if len(too_far):
            time, *antenna = too_far[0]
            of_antenna = "".join(f" of the antenna {antenna_name[i]}" for i in antenna)
            raise ValueError(
                f"The {name}{of_antenna} in the Measurement Set {ms_name!r} at time {time}, "
                f"{ra_dec[(time, *antenna)].tolist()} rad, is 90 degrees or more from the "
                f"reference direction {reference_direction.tolist()} rad of the image."
            )
    turn_of_north = meridian_convergence(reference_direction, pointing_ra_dec)
    return xr.Dataset(
        {
            "PHASE_CENTER_LM": (("time", "lm"), phase_center[:, :2]),
            "POINTING_LM": (("time", "antenna_name", "lm"), pointing[..., :2]),
            "ANTENNA_AXES": (
                ("time", "antenna_name", "antenna_axis", "lm"),
                _antenna_axes(pointing, angle - turn_of_north),
            ),
            "RECEPTOR_ANGLE": (
                ("time", "antenna_name"),
                response["receptor_position_angle"] - turn_of_north,
                {"units": "rad"},
            ),
            "CORRECTED_ANGLE": (
                ("time", "antenna_name"),
                response["corrected_angle"],
                {"units": "rad"},
            ),
            "BEAM_MODEL_MAP": ("antenna_name", response["beam_model_map"]),
        },
        coords={
            "antenna_name": antenna_name,
            "antenna_axis": ["azimuth", "elevation"],
            "lm": ["l", "m"],
        },
        attrs={"circular_receptors": bool(response["circular_receptors"])},
    )


def _antenna_axes(pointing, angle):
    """``[..., 2, 2]`` derivatives of the azimuth and the elevation with ``l`` and ``m``.

    ``pointing`` is ``(l, m, n - 1)``, and ``angle`` (rad) that of increasing elevation
    from the axis ``m`` at the pointing, through east.
    """
    n = 1.0 + pointing[..., 2:]
    # The axes l and m of the tangent point, carried along the great circle to the
    # pointing p: x - x.p / (1 + n) (p + z), where z is the tangent point.
    p_and_z = pointing + [0.0, 0.0, 2.0]
    along = pointing[..., :2] / (1.0 + n)
    l_axis, m_axis = np.moveaxis(
        np.eye(3)[:2] - along[..., None] * p_and_z[..., None, :], -2, 0
    )
    c, s = np.cos(angle)[..., None], np.sin(angle)[..., None]
    azimuth, elevation = s * m_axis - c * l_axis, c * m_axis + s * l_axis
    # On the celestial sphere n changes by -(l dl + m dm) / n.
    return np.stack(
        [
            axis[..., :2] - axis[..., 2:] * pointing[..., :2] / n
            for axis in (azimuth, elevation)
        ],
        axis=-2,
    )
