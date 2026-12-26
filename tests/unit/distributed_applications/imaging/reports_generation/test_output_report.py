"""The section of a report on the image that a run wrote: what the tests of the runs with
Zarr stores and FITS cubes do not show."""

import numpy as np
import pytest

from astroviper.distributed_applications.imaging.reports_generation.output_report import (
    add_output_image,
)
from tests.utils.reports import RecordedReport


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
