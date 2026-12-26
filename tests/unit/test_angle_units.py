"""The angle rule of AGENTS.md, checked on the source without importing it.

Angles are in radians in node_tasks, processing_functions and utils. A name with another
unit of angle in it, for example ``np.deg2rad``, ``u.arcsec`` or ``cell_arcsec``, is thus
an error there, except in the files listed below.
"""

import ast
import re
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "src" / "astroviper"
LAYERS = ("node_tasks", "processing_functions", "utils")

#: The files that can name another unit, with the reason. The test fails when a file does
#: not need its entry, so that this list stays exact.
EXCEPTIONS = {
    "processing_functions/antenna_beams/airy_disk.py": (
        "the CASA image that it reproduces is rounded in degrees and arcmin"
    ),
    "processing_functions/antenna_beams/beam_checks.py": (
        "gives the elevations in its warnings in degrees"
    ),
    "processing_functions/antenna_beams/beam_models.py": (
        "converts the arcmin of the model files and CASA's constants, in degrees"
    ),
    "processing_functions/imaging/config_check/mosaic.py": (
        "gives the distances of the pointings in its error in arcmin"
    ),
    "processing_functions/imaging/config_check/predicates.py": (
        "gives the sizes of the pixels in its error in arcsec"
    ),
    "processing_functions/imaging/config_check/wide_field.py": (
        "gives the radii of the beams in its warning in arcmin"
    ),
    "processing_functions/imaging/residual_update/degrid_sky_model.py": (
        "gives the pointings and the angles of the antennas in its warning in arcsec and degrees"
    ),
    "processing_functions/imaging/utils/data_effect_rows.py": (
        "gives the angles in the text of a report in arcmin or arcsec"
    ),
    "utils/io/chunk_io/fits_blocks.py": "FITS headers are in degrees",
}

OTHER_UNIT = re.compile(
    r"(?:^|_)(?:deg|deg2rad|rad2deg|arcmin|arcsec|arcseconds?|hourangle)(?:_|$)"
    r"|^(?:degrees|radians)$",
    re.IGNORECASE,
)


def names(tree):
    """Each identifier of a module, with its line."""
    for node in ast.walk(tree):
        for field in ("id", "attr", "arg", "name"):
            name = getattr(node, field, None)
            if isinstance(name, str):
                yield getattr(node, "lineno", 0), name


def files_with_other_units():
    found = {}
    for layer in LAYERS:
        for path in sorted((SOURCE / layer).rglob("*.py")):
            lines = [
                f"{line}: {name}"
                for line, name in names(ast.parse(path.read_text()))
                if OTHER_UNIT.search(name)
            ]
            if lines:
                found[str(path.relative_to(SOURCE))] = lines
    return found


def test_the_lower_layers_use_radians():
    found = files_with_other_units()
    assert {file: found[file] for file in found.keys() - EXCEPTIONS.keys()} == {}
    assert EXCEPTIONS.keys() - found.keys() == set()


def test_the_check_finds_other_units():
    source = "a = np.deg2rad(b)\ndef f(cell_arcsec): return u.deg\nmax_rad = degree"
    found = [name for _, name in names(ast.parse(source)) if OTHER_UNIT.search(name)]
    assert sorted(found) == ["cell_arcsec", "deg", "deg2rad"]
