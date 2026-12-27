import numpy as np
import xarray as xr

from astroviper.utils.data_group_tools import (
    create_data_groups_in_and_out,
    modify_data_groups_xds,
)


def primary_beam_support(primary_beam, primary_beam_limit):
    """The pixels that a primary beam allows to clean: at or above the limit, and not 0.

    Every mask, peak and statistic of the pixels that may be cleaned takes them from here.

    Parameters
    ----------
    primary_beam : numpy.ndarray or xarray.DataArray
    primary_beam_limit : float
        The smallest value of the primary beam, not a part of the largest one in the image.

    Returns
    -------
    numpy.ndarray or xarray.DataArray of bool, with the shape of ``primary_beam``
        ``False`` also where the primary beam is not a number.
    """
    support = primary_beam >= primary_beam_limit
    support &= primary_beam != 0
    return support


def primary_beam_of_noise(img_xds, image_data_group_name):
    """The primary beam with which the noise of an image ends, or ``None``.

    The images of an imager with ``beam_models`` have the same noise at all pixels that its
    beams reach. Beyond them they go to 0, or, with a gridder that does not use the beams,
    Stokes Q, U and V have the errors of the primary beam. So the noise of such an image,
    and what is compared with it, is that of the pixels which :func:`primary_beam_support`
    takes. Any other image has the same noise at all its pixels.

    Parameters
    ----------
    img_xds : xarray.Dataset
        The attribute ``method`` of its primary beam tells which imager made it.
    image_data_group_name : str
        The data group with the primary beam.

    Returns
    -------
    numpy.ndarray, [time, frequency, polarization, l, m], or None
        Not a copy.
    """
    data_group = img_xds.attrs.get("data_groups", {}).get(image_data_group_name, {})
    name = data_group.get("primary_beam")
    if name not in img_xds or img_xds[name].attrs.get("method") != "weight_matrix":
        return None
    dims = ("time", "frequency", "polarization", "l", "m")
    return img_xds[name].transpose(*dims).values


def make_mask(
    img_xds: xr.Dataset,
    primary_beam_limit: float,
    image_data_group_in_name="image",
    image_data_group_out_name="image",
    image_data_group_out_modified=None,
    combine_mask=False,
    overwrite=False,
):
    """Create or update a primary-beam limit mask on an image dataset.

    The mask is built from the ``primary_beam`` data variable referenced by
    the input data group: pixels whose primary-beam response meets or
    exceeds ``primary_beam_limit`` are marked ``True``.  The
    result is stored on ``img_xds`` under the data variable named by
    ``image_data_group_out_modified["mask"]`` and the output data group is
    registered (with a UTC timestamp and description) in
    ``img_xds.attrs["data_groups"]``.

    Currently only a primary-beam cutoff mask is supported; the function is
    structured so other mask types can be added later.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image dataset.  Must contain the primary-beam data variable named
        by the input data group, and (when ``combine_mask=True``) the
        existing mask data variable likewise referenced by the input data
        group.  Modified in place: the new mask variable is added (or
        overwritten) and ``attrs["data_groups"]`` is updated.
    primary_beam_limit : float
        Primary-beam cutoff.  Pixels with ``primary_beam >= primary_beam_limit``
        fall inside the mask.  It is the value itself, also when the primary beam
        is below 1 in the whole image.
    image_data_group_in_name : str, optional
        Key in ``img_xds.attrs["data_groups"]`` identifying the data group
        whose ``primary_beam`` (and, if combining, ``mask``) entries drive
        the computation.  Default ``"image"``.
    image_data_group_out_name : str, optional
        Key under which the resulting data group will be stored in
        ``img_xds.attrs["data_groups"]``.  Default ``"image"`` — i.e. update
        the input group in place.
    image_data_group_out_modified : dict, optional
        Role-to-variable-name overrides applied on top of the input data
        group when building the output data group.  Default
        ``{"mask": "MASK"}``: the ``mask`` role resolves to the ``"MASK"``
        data variable on the dataset.
    combine_mask : bool, optional
        If ``True``, combine (logical OR) the new primary-beam mask with the
        existing mask referenced by the input data group's ``mask`` role.
        Requires ``overwrite=True`` because the mask data variable is being
        modified in place.  Default ``False``.
    overwrite : bool, optional
        If ``True``, an existing output mask data variable is overwritten.
        If ``False``, it raises ``ValueError`` (see
        :func:`astroviper.utils.data_group_tools.create_data_groups_in_and_out`).
        Default ``False``.

    Returns
    -------
    None
        ``img_xds`` is modified in place: the new mask data variable is
        added (or overwritten) and ``attrs["data_groups"]`` is updated.

    Notes
    -----
    To use ``combine_mask=True``, ``overwrite`` must also be ``True`` so
    that the existing mask variable can be replaced.
    """
    if image_data_group_out_modified is None:
        image_data_group_out_modified = {"mask": "MASK"}

    # Resolve and validate the input/output data groups.  The helper checks
    # that image_data_group_in_name exists in img_xds.attrs["data_groups"],
    # guards against accidental overwrites when overwrite=False, and builds
    # data_group_out by layering image_data_group_out_modified on top of
    # data_group_in.
    image_data_group_in, image_data_group_out = create_data_groups_in_and_out(
        img_xds,
        data_group_in_name=image_data_group_in_name,
        data_group_out_name=image_data_group_out_name,
        data_group_out_modified=image_data_group_out_modified,
        overwrite=overwrite,
    )

    # In bools of the size of the image, with the attributes of the primary beam.
    primary_beam = img_xds[image_data_group_in["primary_beam"]]
    support = primary_beam_support(primary_beam, primary_beam_limit).assign_attrs(
        primary_beam.attrs
    )
    if combine_mask:
        # Union the threshold mask with the existing mask: a pixel ends up
        # True if either it passes the primary-beam cutoff or it was already
        # True in the input mask.
        img_xds[image_data_group_out["mask"]] = np.logical_or(
            img_xds[image_data_group_in["mask"]], support
        )
        description = f"Mask created with primary_beam_limit {primary_beam_limit}."
    else:
        img_xds[image_data_group_out["mask"]] = support
        description = f"Updated mask with primary_beam_limit {primary_beam_limit}."

    # Register the output data group on img_xds.attrs["data_groups"] and
    # append a UTC timestamp + the description above as an audit-trail
    # entry on the data group itself.
    modify_data_groups_xds(
        img_xds,
        image_data_group_out_name,
        image_data_group_out,
        description=description,
    )
