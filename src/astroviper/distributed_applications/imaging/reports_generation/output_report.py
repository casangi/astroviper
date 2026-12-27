"""The section of a report on the image that a run wrote."""

from __future__ import annotations

import os

# The FITS header keys listed for every file of a FITS output.
FITS_HEADER_KEYS = (
    "BUNIT",
    "CTYPE1",
    "CTYPE2",
    "CTYPE3",
    "CTYPE4",
    "NAXIS1",
    "NAXIS2",
    "NAXIS3",
    "NAXIS4",
    "RADESYS",
    "SPECSYS",
    "RESTFRQ",
    "TELESCOP",
    "DATE-OBS",
    "CASAMBM",
    "BMAJ",
    "BMIN",
    "BPA",
)


def add_output_image(document, image_store, output_image_format, available):
    """The output image dataset as XRADIO shows it: its dimensions,
    coordinates and data variables, the data groups, the coordinate system,
    the attributes of the sky images, the schema version and the check of
    the store against the image schema; the files and their main header keys
    for FITS output.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    image_store : str
        The Zarr store, or the directory of the FITS files.
    output_image_format : {"zarr", "fits"}
    available : set of str
        The keys of the variables that the run kept.
    """
    import pandas as pd
    import xradio.image

    from astroviper.distributed_applications.imaging.reports_generation.run_images import (
        and_text,
    )
    from astroviper.distributed_applications.reports.report import (
        add_dataset_tables,
        add_schema_check,
        file_name,
    )

    document.section("Output image dataset")
    is_fits = output_image_format == "fits"
    document.text(
        f"The images are {'FITS files in the directory' if is_fits else 'in the Zarr store'}"
        f" {file_name(image_store)}."
    )
    with document.fold("The variables that the run kept"):
        document.text(f"{', '.join(sorted(available))}.")
    if is_fits:
        from astropy.io import fits

        rows = {}
        for name in sorted(os.listdir(image_store)):
            if name.endswith(".fits"):
                header = fits.getheader(os.path.join(image_store, name))
                rows[name] = {key: header.get(key, "") for key in FITS_HEADER_KEYS}
        with document.fold("The FITS files with their main header keys"):
            document.table(
                pd.DataFrame.from_dict(rows, orient="index").rename_axis("file").T
            )
        if any(".tt" in name for name in rows):
            document.note(
                "XRADIO opens the file of each Taylor term as an image of its own: the "
                "dimensions, the data groups and the check against the image schema are "
                "given for a Zarr store only."
            )
            return
        files = {
            name[: -len(".fits")].lower(): os.path.join(image_store, name)
            for name in rows
        }
        img_xds = xradio.image.open_image(files)
    else:
        img_xds = xradio.image.open_image(image_store)
    meaning = "The images are complete, and XRADIO can read them."
    if "taylor_term" in img_xds.dims:
        meaning = "The images are complete; XRADIO has no schema for Taylor terms yet."
    issues = xradio.image.check_image(img_xds)
    names = _names_without_a_schema(issues)
    if names:
        meaning += (
            " The schema does not have these names yet, which AstroVIPER gives to parts of "
            f"an image: {and_text(names)}."
        )
    add_schema_check(document, issues, "The image dataset", meaning)
    add_dataset_tables(document, img_xds, "the image dataset")
    with document.fold("The data groups and the attributes of the image dataset"):
        _add_attributes(document, img_xds)


def _names_without_a_schema(issues):
    """The roles of a data group and the dimensions that AstroVIPER writes and the schema of
    XRADIO does not have, in the order of the definitions of the images."""
    from astroviper.utils.io.image_store import (
        imaging_data_variable_data_group_roles,
        imaging_data_variables_and_dims_double_precision,
    )

    names = [role for _, role in imaging_data_variable_data_group_roles.values()]
    for definition in imaging_data_variables_and_dims_double_precision.values():
        names += definition["dims"]
    messages = [issue.message for issue in issues]
    return [
        name
        for name in dict.fromkeys(names)
        if any(f"'{name}'" in message for message in messages)
    ]


def _add_attributes(document, img_xds):
    """The data groups, the attributes and the schema version of an image dataset."""
    import xradio.image

    from astroviper.distributed_applications.reports.report import add_tree

    add_tree(
        document,
        dict(img_xds.attrs.get("data_groups", {})),
        caption="The data groups of the image dataset: role -> data variable.",
    )
    add_tree(
        document,
        {
            key: value
            for key, value in img_xds.attrs.items()
            if key not in ("data_groups", "input_validation")
        },
        caption="The attributes of the image dataset (coordinate_system_info: the "
        "reference direction with its frame and equinox, the projection and its "
        "parameters, the native pole and the pixel transformation matrix).",
    )
    add_tree(
        document,
        {
            name: dict(variable.attrs)
            for name, variable in img_xds.data_vars.items()
            if variable.attrs.get("type") == "sky"
        },
        caption="The attributes of the images of the sky (type, units, telescope, "
        "observer, obsdate, pointing centre, object name, sub_type, beam_fit_params).",
    )
    document.text(
        f"Schema version {img_xds.attrs.get('schema_version')} (this XRADIO's "
        f"{getattr(xradio.image.schema, 'IMAGE_SCHEMA_VERSION', '?')})."
    )
