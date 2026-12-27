"""The section of a report on the image that a run wrote: what the tests of the runs with
Zarr stores and FITS cubes do not show."""

import numpy as np
import pytest
import xradio.image

from astroviper.distributed_applications.imaging.reports_generation.output_report import (
    add_output_image,
)
from astroviper.utils.io.image_store import (
    image_data_groups_for_kept_variables,
    imaging_data_variables_and_dims_double_precision,
)
from tests.utils.reports import RecordedReport


def test_names_that_the_schema_does_not_have(monkeypatch):
    """The fold with the check tells which names wait for XRADIO, if an image has some."""
    img_xds = xradio.image.make_empty_sky_image(
        phase_center=[0.1, 0.2],
        image_size=[4, 4],
        cell_size=[-1e-5, 1e-5],
        frequency_coords=[3e9],
        pol_coords=["I"],
        time_coords=[0],
    )
    monkeypatch.setattr(xradio.image, "open_image", lambda _: img_xds)
    sizes = {**img_xds.sizes, "point_source": 2, "sky_dir_label": 2}
    keep = ["sky_restored"]
    for more, names in (
        ([], ""),
        (["sky_restored_primary_beam_corrected"], "sky_primary_beam_corrected"),
        (
            ["point_source_flux", "point_source_ra_dec"],
            "point_source_flux, point_source_ra_dec, sky_primary_beam_corrected, "
            "point_source and sky_dir_label",
        ),
    ):
        keep += more
        for key in keep:
            definition = imaging_data_variables_and_dims_double_precision[key]
            dims = definition["dims"]
            shape = [sizes[dim] for dim in dims]
            attributes = {"type": "sky", **definition.get("attrs", {})}
            img_xds[definition["name"]] = (dims, np.zeros(shape), attributes)
        img_xds.attrs["data_groups"] = {
            group: {**members, "date": "today", "description": "a test"}
            for group, members in image_data_groups_for_kept_variables(keep).items()
        }
        document = RecordedReport()
        add_output_image(document, "small.img.zarr", "zarr", set(keep))
        text = " ".join(text for (text,) in document.arguments("text"))
        assert ("conforms to its XRADIO schema" in text) == (not names)
        assert ("gives to parts of an image: " + names + "." in text) == bool(names)


def test_fits_files_of_taylor_terms(tmp_path):
    """A table of the files with their headers, and why the data set is not shown."""
    fits = pytest.importorskip("astropy.io.fits")
    names = [
        f"{name}.tt{k}.fits" for name in ("SKY_MODEL", "SKY_RESIDUAL") for k in (0, 1)
    ]
    for name in names:
        file = fits.PrimaryHDU(np.zeros((1, 1, 4, 6), np.float32))
        file.header["BUNIT"] = "Jy/pixel" if "MODEL" in name else "Jy/beam"
        file.writeto(tmp_path / name)
    (tmp_path / "notes.txt").write_text("no image")
    document = RecordedReport()
    add_output_image(document, str(tmp_path), "fits", {"sky_residual", "sky_model"})
    ((table,),) = document.arguments("table")
    assert table.loc["BUNIT"].to_dict() == {
        name: "Jy/pixel" if "MODEL" in name else "Jy/beam" for name in names
    }
    assert set(table.loc["NAXIS1"]) == {6} and set(table.loc["TELESCOP"]) == {""}
    texts = [text for (text,) in document.arguments("text")]
    assert texts == [
        f"The images are FITS files in the directory {tmp_path.name}.",
        "sky_model, sky_residual.",
    ]
    ((note,),) = document.arguments("note")
    assert note.startswith("XRADIO opens the file of each Taylor term as an image")
