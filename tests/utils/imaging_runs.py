"""The images of a run that are known, for the tests of the reports of the imaging
applications: sources and noise that are put into them, their statistics, a record of the
deconvolution, and what a recorded report holds."""

import numpy as np
import xarray as xr
from astropy.coordinates import Angle

from astroviper.distributed_applications.imaging.reports_generation.run_images import (
    RunImages,
)
from astroviper.distributed_applications.imaging.reports_generation.run_report import (
    RunReport,
)
from astroviper.processing_functions.visibility_prediction.point_source_list import (
    PointSources,
    make_point_source_list,
    set_point_sources_of_channel,
)
from tests.utils.reports import RecordedReport

ARCSEC = np.pi / 180.0 / 3600.0
DIMS = ("time", "frequency", "polarization", "l", "m")
SIZE = 128
WIDTH = 6.0  # of the restoring beam in pixels of 1 arcsec
NOISE = 1e-4
LIMIT = 0.2
AREA = np.pi / (4.0 * np.log(2.0)) * WIDTH**2  # of the beam in pixels
# Places in pixels to the east and to the north, the brightness I, Q, U, V at the peak on
# the sky in Jy/beam, and the width of the convolved source in pixels.
SOURCES = (
    ((0, 0), (1.0, 0.1, -0.05, 0.02), WIDTH),
    ((25, -20), (0.05, 0.0, 0.0, 0.0), WIDTH),
    ((-30, 34), (0.02, 0.0, 0.004, 0.0), 2 * WIDTH),
)
SPECTRUM = (0.8, 1.0, 0.9, 0.7, 0.6, 0.5)
RESTORED = {"SKY_RESTORED", "SKY_RESTORED_PRIMARY_BEAM_CORRECTED"}

# Of the simulated processing set: the right ascension and declination (FK5) of its field in
# radians, and the number of its antennas.
FIELD_CENTRE = np.array(
    [
        Angle("19h59m28.5s").rad,
        Angle("+40d44m01.5s").rad,
    ]
)
N_ANTENNA = 8


def first_number(text):
    """The first number of a cell of a table."""
    return float(text.replace("\N{MINUS SIGN}", "-").replace(",", "").split()[0])


def in_jansky(column):
    """The factor that gives the numbers of a column of a table in Jy, from the unit in its
    name, as 0.001 for ``"rms (mJy per beam)"``; 1 for a column with another unit."""
    unit = column[column.rindex("(") + 1 : -1]
    prefix = unit.split(" ")[0].removesuffix("Jy") if "Jy" in unit else ""
    return {"": 1.0, "m": 1e-3, "\N{MICRO SIGN}": 1e-6, "n": 1e-9}[prefix]


def column_with(document, column):
    """The first column of a recorded report whose name starts so, and the factor that gives
    its numbers in Jy."""
    table = table_with(document, column)
    name = next(name for name in table.columns if str(name).startswith(column))
    return table[name], in_jansky(name)


def squared_distance(place):
    """The squared distance of the pixels from a place, in pixels."""
    offset = np.arange(SIZE) - SIZE // 2
    return (-offset[:, None] - place[0]) ** 2 + (offset[None, :] - place[1]) ** 2


def primary_beam(squared_distance):
    """The primary beam at a squared distance from the centre, in pixels."""
    return 0.5 ** (squared_distance / 45.0**2)


def images_of_a_run(
    n_channels=2, stokes="IQUV", axis="frequency", seed=1, sources=SOURCES
):
    """The images of a run that recovered all ``sources``, with noise in its residual."""
    from xradio.image import make_empty_sky_image

    xds = make_empty_sky_image(
        phase_center=np.array([1.0, 0.2]),
        image_size=[SIZE, SIZE],
        cell_size=np.array([-ARCSEC, ARCSEC]),
        frequency_coords=3e9 + 1e8 * np.arange(n_channels),
        pol_coords=list("IQUV") if stokes == "IQUV" else list(stokes),
        time_coords=[0],
        do_sky_coords=False,
    )
    shape = (1, n_channels, len(stokes), SIZE, SIZE)
    level = np.broadcast_to(primary_beam(squared_distance((0, 0))), shape).copy()
    sky, model = np.zeros(shape), np.zeros(shape)
    for place, brightness, width in sources:
        apparent = np.outer(SPECTRUM[:n_channels], brightness[: len(stokes)])
        apparent *= primary_beam(place[0] ** 2 + place[1] ** 2)
        source = 0.5 ** (squared_distance(place) / (0.5 * width) ** 2)
        sky[0] += np.multiply.outer(apparent, source)
        flux = apparent * (width / WIDTH) ** 2
        model[0, ..., SIZE // 2 - place[0], SIZE // 2 + place[1]] += flux
    residual = NOISE * np.random.default_rng(seed).normal(size=shape)
    restored = sky + residual
    beams = np.tile([WIDTH * ARCSEC, WIDTH * ARCSEC, 0.0], (*shape[:3], 1))
    psf = 0.5 ** (squared_distance((0, 0)) / (0.5 * WIDTH) ** 2)
    xds = xds.assign(
        SKY_RESTORED=(DIMS, restored),
        SKY_RESTORED_PRIMARY_BEAM_CORRECTED=(
            DIMS,
            np.where(level >= LIMIT, restored / level, np.nan),
        ),
        SKY_RESIDUAL=(DIMS, residual),
        SKY_MODEL=(DIMS, model),
        PRIMARY_BEAM=(DIMS, level),
        POINT_SPREAD_FUNCTION=(DIMS, np.broadcast_to(psf, shape).copy()),
        BEAM_FIT_PARAMS_SKY_RESTORED=((*DIMS[:3], "beam_params_label"), beams),
        BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION=((*DIMS[:3], "beam_params_label"), beams),
    )
    if axis != "frequency":
        # As taylor_images.taylor_images gives them: one primary beam, point spread function
        # and restoring beam for all terms, and the reference frequency.
        xds = xds.drop_vars("frequency").rename({"frequency": axis})
        for name in xds.data_vars:
            if name == "PRIMARY_BEAM" or "SPREAD" in name or "BEAM_FIT" in name:
                xds[name] = xds[name].isel({axis: 0})
        xds = xds.assign_coords({axis: np.arange(n_channels), "frequency": 3e9})
    return xds


def give_list(xds, sources_of_channels, max_point_sources=30):
    """Give the sky model of the images of a run a list of point sources: for each channel
    their flux on the sky ``[n_source, 4]`` in Jy and their right ascension and declination
    ``[n_source, 2]`` in radians."""
    xds["SKY_RESIDUAL"].attrs["sky_convention"] = "flat_noise"
    groups = xds.attrs.setdefault("data_groups", {})
    groups.setdefault("residual", {"sky": "SKY_RESIDUAL"})
    groups.setdefault("model", {"sky": "SKY_MODEL"})
    make_point_source_list(xds, max_point_sources)
    for channel, sources in enumerate(sources_of_channels):
        set_point_sources_of_channel(xds, (0, channel), PointSources(*sources))


def statistics_of(xds):
    """The statistics of the images of a run that its report takes."""
    found = {}
    corrected = "SKY_RESTORED_PRIMARY_BEAM_CORRECTED"
    for name in ("SKY_RESIDUAL", "SKY_RESTORED", corrected, "SKY_MODEL"):
        if name not in xds:
            continue
        image = xds[name]
        largest, smallest = image.max(("l", "m")), image.min(("l", "m"))
        found[name.lower()] = xr.Dataset(
            {
                "max": largest,
                "min": smallest,
                "peak": largest.where(largest > -smallest, smallest),
                "sum": image.sum(("l", "m")),
                "rms": np.sqrt((image**2).mean(("l", "m"))),
                "median": image.median(("l", "m")),
                "mad_sigma": xr.where(largest > smallest, NOISE, 0.0),
            }
        )
    if "sky_residual" in found:
        residual = found["sky_residual"]
        residual["sensitivity"] = xr.full_like(residual["max"], 0.8 * NOISE)
        residual["entropy"] = xr.full_like(residual["max"], 7.25)
    return found


def report_of(xds, return_dict=None, parameters=None, **options):
    """The report of a run with the images ``xds`` and their statistics."""
    statistics = statistics_of(xds)
    noise = None
    if "sky_residual" in statistics:
        noise = statistics["sky_residual"]["mad_sigma"]
    images = RunImages(xds, primary_beam_limit=LIMIT, noise=noise)
    return RunReport(
        {"image_statistics": statistics, **(return_dict or {})},
        parameters,
        images,
        **options,
    )


def all_sections(run):
    """All sections of a report, but for the processing."""
    document = RecordedReport()
    run.add_summary(document)
    run.add_comparison(document)
    run.add_images(document)
    run.add_quality(document)
    run.add_convergence(document)
    run.add_method(document)
    notes = [note for (note,) in document.arguments("note")]
    assert not [note for note in notes if "could not be" in note], notes
    return document, notes


def figures_of(document):
    """``{name: figure}`` of a recorded report."""
    return {name: figure for figure, name, _ in document.arguments("figure")}


def tables_of(document):
    """The tables of a recorded report."""
    return [args[0] for name, args, _ in document.calls if name == "table"]


def table_with(document, column):
    """The first table with a column whose name starts so."""
    return next(
        table
        for table in tables_of(document)
        if any(str(name).startswith(column) for name in table.columns)
    )


def summary_of(document):
    """``{quantity: value}`` of the summary of a recorded report."""
    table = table_with(document, "quantity")
    return dict(zip(table["quantity"], table["value"], strict=True))


def deconvolution_record(n_channels=1, stokes="IQUV", n_cycles=3, **fields):
    """The record of a run: ``{key: fields}`` as in ``return_dict["deconvolution"]``."""
    from astroviper.processing_functions.imaging.utils.imaging_dict import Key

    record = {}
    for channel in range(n_channels):
        for pol, label in enumerate(stokes):
            peak = 1.0 / (1 + pol) * 4.0 ** -np.arange(n_cycles + 1)
            record[Key(0, pol, channel)] = {
                "stokes": label,
                "frequency": 3e9 + 1e8 * channel,
                "n_cycles": n_cycles,
                "iter_total": 10 * n_cycles,
                "iter_done": [10] * n_cycles,
                "start_peakres": list(peak[:-1]),
                "peakres_start": float(peak[0]),
                "peakres_final": float(peak[-1]),
                "peakres": list(peak[1:]),
                "threshold_per_cycle": list(0.3 * peak[:-1]),
                "model_flux": list(1.0 - peak[1:]),
                "masksum": [500] * n_cycles,
                "model_update_stop_code": [2] * n_cycles,
                "stop_code_imaging": 9,
                **{name: function(pol, channel) for name, function in fields.items()},
            }
    return record
