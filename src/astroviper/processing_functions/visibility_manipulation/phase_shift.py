"""Phase shift of the visibilities of a measurement set to another phase centre."""

import numpy as np
import xarray as xr
import xradio.measurement_set  # noqa: F401 -- registers the xr_ms accessor
from scipy.constants import speed_of_light

from astroviper.processing_functions.coordinates.coordinate_transforms import (
    calculate_uvw_rotation,
    tangent_plane_uvw,
)
from astroviper.utils.data_group_tools import (
    create_data_groups_in_and_out,
    modify_data_groups_xds,
)


def phase_shift_visibilities(
    ms_xdt,
    new_phase_center,
    *,
    common_tangent_reprojection=False,
    ms_data_group_in_name="base",
    ms_data_group_out_name="phase_shifted",
    ms_data_group_out_modified=None,
    overwrite=False,
):
    """Move the phase centre of a measurement set to ``new_phase_center``.

    The uvw coordinates are rotated to the new phase centre and the visibilities
    are multiplied by the phase of a source there, as CASA's ``UVWMachine`` does.
    The phases are calculated in double precision and the shifted visibilities
    keep the dtype of the input.

    Parameters
    ----------
    ms_xdt : xarray.DataTree
        Measurement set of one field. Changed in place: the shifted visibilities,
        the rotated uvw coordinates, the field-and-source dataset with the new
        phase centre and the output data group are added.
    new_phase_center : array_like
        Right ascension and declination of the new phase centre, in radians and
        in the frame of ``FIELD_PHASE_CENTER_DIRECTION``.
    common_tangent_reprojection : bool, default False
        Project the field onto the tangent plane at ``new_phase_center``, for a
        mosaic that is gridded without a ``w`` term. With ``(l, m, n)`` the
        direction cosines of the old phase centre at the new one, the uvw
        coordinates become ``(u - w l / n, v - w m / n, w / n)``. The phase of a
        source at the angle ``theta`` from the old phase centre is then
        ``2 pi (u l + v m + w (cos(theta) - 1)) frequency / c``, with its own
        ``(l, m)`` at the new phase centre. So a gridder that ignores ``w`` puts
        the old phase centre at its exact place. A gridder with the term
        ``w (n - 1)`` needs the data of ``common_tangent_reprojection=False``.
    ms_data_group_in_name : str, default "base"
        Data group of the visibilities and uvw coordinates that are shifted.
    ms_data_group_out_name : str, default "phase_shifted"
        Data group of the result.
    ms_data_group_out_modified : dict, optional
        Names of the new data variables by role. Default: ``VISIBILITY_PHASE_SHIFTED``,
        ``UVW_PHASE_SHIFTED`` and ``field_and_source_phase_shifted_xds``.
    overwrite : bool, default False
        Replace the variables of the output data group if they exist.

    Raises
    ------
    ValueError
        The measurement set has more than one field.
    """
    data_group_in, data_group_out = create_data_groups_in_and_out(
        ms_xdt,
        data_group_in_name=ms_data_group_in_name,
        data_group_out_name=ms_data_group_out_name,
        data_group_out_modified={
            "correlated_data": "VISIBILITY_PHASE_SHIFTED",
            "uvw": "UVW_PHASE_SHIFTED",
            "field_and_source": "field_and_source_phase_shifted_xds",
            **(ms_data_group_out_modified or {}),
        },
        overwrite=overwrite,
    )
    field_and_source_xds = ms_xdt.xr_ms.get_field_and_source_xds(ms_data_group_in_name)
    phase_center = field_and_source_xds.FIELD_PHASE_CENTER_DIRECTION
    if phase_center.sizes["field_name"] != 1:
        raise ValueError(
            "The phase shift takes a measurement set of one field; this one has "
            f"{phase_center.sizes['field_name']}."
        )
    new_phase_center = np.asarray(new_phase_center, dtype=np.float64)
    uvw = ms_xdt[data_group_in["uvw"]]
    if common_tangent_reprojection:
        shifted_uvw, phase_center_lm = tangent_plane_uvw(
            uvw.values,
            np.broadcast_to(phase_center.values, (len(uvw), 2)),
            new_phase_center,
        )
        path = shifted_uvw[..., :2] @ -phase_center_lm[0]
    else:
        uvw_rotation, direction = calculate_uvw_rotation(
            phase_center.values[0], new_phase_center
        )
        shifted_uvw = uvw.values @ uvw_rotation
        path = shifted_uvw @ direction
    phase_per_metre = -2j * np.pi * ms_xdt.frequency.values / speed_of_light
    phasor = np.exp(path[..., np.newaxis] * phase_per_metre)

    visibility = ms_xdt[data_group_in["correlated_data"]]
    shifted = np.empty_like(visibility.values)
    np.multiply(
        visibility.values, phasor[..., np.newaxis], out=shifted, casting="same_kind"
    )

    shifted_field = field_and_source_xds.copy(deep=False)
    shifted_field["FIELD_PHASE_CENTER_DIRECTION"] = phase_center.copy(
        data=new_phase_center[np.newaxis]
    )
    ms_xdt[data_group_out["uvw"]] = uvw.copy(data=shifted_uvw)
    ms_xdt[data_group_out["correlated_data"]] = visibility.copy(data=shifted)
    ms_xdt[data_group_out["field_and_source"]] = xr.DataTree(shifted_field)
    modify_data_groups_xds(
        ms_xdt,
        data_group_out_name=ms_data_group_out_name,
        data_group_out=data_group_out,
        description=(
            "Visibilities projected onto the tangent plane at a new phase centre, "
            "for a gridder without a w term."
            if common_tangent_reprojection
            else "Visibilities shifted to a new phase centre."
        ),
    )
