"""The sections of a report that only a continuum image has: its spectral index, and its
Taylor terms and its spectral index against those of the known sky."""

from __future__ import annotations

import numpy as np

from astroviper.distributed_applications.imaging.reports_generation.known_sky_report import (
    MAX_BEAMS_IN_IMAGE,
    MAX_LISTED_SOURCES,
)
from astroviper.distributed_applications.imaging.reports_generation.run_images import (
    plane_name,
    rms,
)
from astroviper.distributed_applications.imaging.reports_generation.taylor_images import (
    INDEX_TIMES_NOISE,
    LARGEST_INDEX_ERROR,
    SpectralIndex,
)

# What the spectral index is and where it is given, for the texts and the figures.
_WHERE = (
    f"where Taylor term 0 is brighter than {INDEX_TIMES_NOISE:g} times its noise and the "
    f"error of the index is not above {LARGEST_INDEX_ERROR:g}"
)


def spectral_index_rows(images, sources):
    """The spectral index of the brightest source, for the table of
    :func:`~astroviper.distributed_applications.imaging.reports_generation.imaging_report.add_summary`."""
    if images.spectral_index is None or sources is None or not len(sources.places):
        return []
    (text,) = images.spectral_index.columns(sources.places[:1])["spectral index"]
    if images.spectral_index.why_unknown:
        text = "not known: its error is too large"
    return [("Spectral index of the brightest source", text)]


def add_spectral_index(document, images, sources):
    """The spectral index of the brightest sources, a figure.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    images : RunImages
        With a ``spectral_index``.
    sources : Sources or None
    """
    from astroviper.distributed_applications.imaging.reports_generation.imaging_report import (
        SOURCES_PER_FIGURE,
        cut_outs,
        image_panel,
    )
    from astroviper.distributed_applications.reports.report_plots import plot_sources

    index = images.spectral_index
    document.subsection("Spectral index")
    document.text(
        "The spectral index is Taylor term 1 divided by Taylor term 0 of the restored "
        f"image. It is given {_WHERE}. Its error is one standard deviation from the noise "
        "of the image alone, without those of the calibration and of the primary beam."
    )
    if sources is None or not len(sources.places):
        document.note("No source was found.")
        return
    if index.why_unknown:
        document.note(index.why_unknown)
        return
    shown, regions = cut_outs(images, 0, sources)
    label = images.stokes[images.first_plane]
    planes = images.planes(images.restored, 0, label)
    parts = [
        [plane[region["l"], region["m"]] for plane in (index.value, index.error)]
        for region in regions[:SOURCES_PER_FIGURE]
    ]
    shown = shown[:SOURCES_PER_FIGURE]
    limits = [_scale_of(part[k] for part in parts) for k in (0, 1)]
    for cut_out, region, part in zip(shown, regions, parts, strict=False):
        cut_out["panels"] = [
            {
                **image_panel(images.restored, planes.isel(region), None),
                "title": "Taylor term 0",
            },
            _index_panel(part[0], "Spectral index", limits[0]),
            _index_panel(part[1], "Error of the index", limits[1], signed=False),
        ]
    n_more = len(sources.places) - len(shown)
    document.figure(
        plot_sources(
            shown,
            "The spectral index of the brightest sources",
            f"{plane_name(label)}. {images.restored_name}.",
            f"The spectral index is given {_WHERE}. This error is that of the noise alone."
            + (f" {n_more} more sources are in the table." if n_more > 0 else ""),
            beam=images.beam(0),
        ),
        "spectral_index_of_the_sources",
    )


def _scale_of(planes):
    """The end of a scale that shows most pixels of some planes: the few with the largest
    values are those at the edge of a source, where the noise is large."""
    values = np.concatenate([np.abs(plane[np.isfinite(plane)]) for plane in planes])
    return float(np.percentile(values, 98)) if values.size else None


def _index_panel(plane, title, limit, quantity=None, signed=True, note=None):
    """The panel of a spectral index or of its error."""
    return {
        "plane": plane,
        "title": title,
        "quantity": quantity or title,
        "unit": "",
        "signed": signed,
        "limit": limit or None,
        "note": note,
    }


# --------------------------------------------------------------------------------------
# Against the known sky
# --------------------------------------------------------------------------------------


def add_known_taylor_terms(document, comparison, views, sources):
    """The Taylor terms from 1 on and the spectral index of an image against those of the
    known sky, in the total intensity.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    comparison : KnownTaylorTerms
    views : list of _View
        The parts of the image that have figures of Taylor term 0.
    sources : numpy.ndarray, [n_source, 2]
        The pixels of the brightest compact sources of the known sky.
    """
    if comparison.n_channels == 1:
        return
    views = [view for view in views if view.name != "_largest_error"]
    parts, at_sources = _parts_of_the_terms(comparison, views, sources)
    others = " and ".join(str(term) for term in range(1, comparison.n_channels))
    title = f"Taylor term{'s' if comparison.n_channels > 2 else ''} {others}"
    document.subsection(title)
    for view, terms in zip(views, parts, strict=True):
        document.figure(
            _draw_known_terms(comparison, view, terms, title),
            f"true_sky_comparison{view.name}_taylor_terms",
        )
    _add_table_of_the_terms(document, comparison)
    if comparison.noise_model is None:
        return
    document.subsection("The spectral index against the true one")
    document.text(
        "The true spectral index is Taylor term 1 divided by Taylor term 0 of the true "
        f"sky with the beam. Both indices are given {_WHERE}."
    )
    why_unknown = []
    width = comparison.beam_width(0) / comparison.cell_size
    for view, terms in zip(views, parts, strict=True):
        length = max(axis.stop - axis.start for axis in view.region.values())
        # The sources of a wider image are too small for a map.
        if length <= MAX_BEAMS_IN_IMAGE * width:
            why_unknown.append(_add_known_index(document, comparison, view, terms))
    why_unknown.append(_add_index_of_sources(document, comparison, sources, at_sources))
    if all(why_unknown):
        document.note(why_unknown[0])


def _parts_of_the_terms(comparison, views, sources):
    """The total intensity of all terms against the known sky: a list of comparisons
    ``(l, m)`` for each of the ``views``, and the known sky and the restored image at the
    ``sources``, ``[n_terms, 2, n_source]``."""
    from astroviper.processing_functions.image_analysis.known_sky_comparison import (
        comparison_of_region,
    )

    stokes = [comparison.stokes[comparison.first_plane]]
    parts, at_sources = [[] for _ in views], []
    for term in range(comparison.n_channels):
        planes = comparison.compare(term, stokes)
        for view, terms in zip(views, parts, strict=True):
            peak = float(terms[0]["PEAK"]) if terms else None
            part = (
                comparison_of_region(planes, view.region, peak)
                if view.own_peak
                else planes.isel(view.region)
            )
            terms.append(part.isel(polarization=0).copy(deep=True))
        at_sources.append(
            [
                planes[name].values[(0, *sources.T)].astype(np.float64)
                for name in ("KNOWN_SKY", "RESTORED")
            ]
        )
    return parts, np.array(at_sources)


def _draw_known_terms(comparison, view, terms, title):
    """The figure of the Taylor terms from 1 on in a view, a row for each of them."""
    from astroviper.distributed_applications.reports.figure_style import (
        brightness_unit,
        number_text,
    )
    from astroviper.distributed_applications.reports.report_plots import (
        plot_known_sky_comparison,
    )

    label = comparison.stokes[comparison.first_plane]
    peak = float(terms[0]["PEAK"])
    rows = []
    for term, part in enumerate(terms[1:], start=1):
        noise = comparison.noise_of(term, [label])
        noise = np.nanmin(noise.isel(view.region) if np.ndim(noise) else noise)
        rows.append(
            {
                "name": f"Taylor term {term}",
                "known_sky": part["KNOWN_SKY"].where(part["COMPARED"]).values,
                "restored": part["RESTORED"].where(part["COMPARED"]).values,
                "error": part["ERROR"].values,
                "signed": True,
                "stretch": "asinh",
                "noise": float(noise) if np.isfinite(noise) else None,
                "at_least": max(0.01 * peak, 10.0 * np.nan_to_num(noise)),
            }
        )
    factor, unit = brightness_unit(peak)
    where = " in this region" if view.own_peak else ""
    what = "The restored image" if not view.name else view.title
    return plot_known_sky_comparison(
        rows,
        terms[0]["l"].values,
        terms[0]["m"].values,
        f"{what} against the true sky: {title}",
        f"{plane_name(label)}, reference frequency "
        f"{comparison.frequency[0] / 1e9:.6g} GHz. {comparison.restored_name}.",
        "Taylor term 1 is the brightness at the reference frequency times the spectral "
        "index. F = (restored image \N{MINUS SIGN} true sky with the beam) / peak; the "
        "peak is the largest value of the true sky with the beam in Taylor term 0"
        f"{where}, {number_text(peak * factor, 3)} {unit}."
        + (" Each row has scales of its own." if len(rows) > 1 else ""),
        comparison.beam(0),
        f"Grey: not compared, the primary beam is below {comparison.primary_beam_limit:g}.",
        one_scale=False,
    )


def _add_table_of_the_terms(document, comparison):
    """The errors of all Taylor terms and all Stokes planes."""
    import pandas as pd

    from astroviper.distributed_applications.reports.figure_style import part_unit

    statistics = comparison.statistics.sel(polarization=comparison.stokes)
    statistics = statistics.transpose("taylor_term", "polarization")
    columns = {
        "largest |F|": statistics["LARGEST_ERROR"].values,
        "rms of F": statistics["RMS_ERROR"].values,
        "noise / peak": statistics["NOISE"].values / statistics["PEAK"].values[:, None],
    }
    if "LARGEST_MODEL_ERROR" in statistics:
        columns["model alone, largest error"] = statistics["LARGEST_MODEL_ERROR"].values
        columns["model alone, rms error"] = statistics["RMS_MODEL_ERROR"].values
    factor, unit = part_unit(float(np.nanmax(columns["largest |F|"])))
    text = (
        "The errors of all Taylor terms, as parts of the peak of the total intensity of "
        "Taylor term 0, of all compared pixels of the image."
    )
    if comparison.channels.continuum_mode == "mfs" and comparison.corrected:
        text += (
            " The restored terms are the quotient of two fitted polynomials, those of the "
            "image and of the primary beam. This is not exact away from the centre of the "
            "primary beam: F holds this error, too."
        )
    document.table(
        pd.DataFrame(
            {
                f"{name} ({unit})": factor * values.ravel()
                for name, values in columns.items()
                if np.isfinite(values).any()
            },
            index=pd.MultiIndex.from_product(
                [statistics["channel"].values, comparison.stokes],
                names=["Taylor term", "Stokes"],
            ),
        ),
        caption=text,
    )


def _add_known_index(document, comparison, view, terms):
    """The figure of the spectral index in a view against the true one; returns why there
    is none, or an empty text."""
    from astroviper.distributed_applications.reports.figure_style import number_text
    from astroviper.distributed_applications.reports.report_plots import (
        plot_sky_images,
    )

    restored, known = (
        [part[name].where(part["COMPARED"]).values for part in terms[:2]]
        for name in ("RESTORED", "KNOWN_SKY")
    )
    label = comparison.stokes[comparison.first_plane]
    index = SpectralIndex(
        restored,
        comparison.noise_model,
        label,
        comparison.corrected,
        tuple(view.region.values()),
    )
    if index.why_unknown:
        return index.why_unknown
    with np.errstate(divide="ignore", invalid="ignore"):
        true = np.where(np.isfinite(index.value), known[1] / known[0], np.nan)
    difference = index.value - true
    limit = _scale_of([true, index.value])
    largest = float(np.nanmax(np.abs(difference)))
    expected = rms(difference / index.error)
    document.figure(
        plot_sky_images(
            [
                _index_panel(true, "True spectral index", limit, "Spectral index"),
                _index_panel(
                    index.value, "Spectral index of the image", limit, "Spectral index"
                ),
                _index_panel(
                    difference,
                    "Difference (image \N{MINUS SIGN} true)",
                    _scale_of([difference]),
                    "Difference of the index",
                    note=f"largest {number_text(largest, 2)}",
                ),
                _index_panel(
                    index.error,
                    "Error of the index from the noise",
                    _scale_of([index.error]),
                    "Error of the index",
                    signed=False,
                ),
            ],
            terms[0]["l"].values,
            terms[0]["m"].values,
            "The spectral index against the true one"
            + (f": {view.title[0].lower()}{view.title[1:]}" if view.name else ""),
            f"{plane_name(label)}. {comparison.restored_name}.",
            f"The index is given {_WHERE}. The rms of the difference is "
            f"{number_text(rms(difference), 2)}, and {number_text(expected, 2)} times the "
            "error from the noise.",
            comparison.beam(0),
        ),
        f"true_sky_comparison{view.name}_spectral_index",
    )
    return ""


def _add_index_of_sources(document, comparison, places, at_sources):
    """The spectral index of the brightest compact sources of the known sky at their
    ``places [n_source, 2]``, with the values ``at_sources`` of
    :func:`_parts_of_the_terms`; returns why there is none, or an empty text."""
    import pandas as pd

    from astroviper.distributed_applications.imaging.reports_generation.imaging_report import (
        with_noise,
    )
    from astroviper.distributed_applications.reports.figure_style import (
        angle_unit,
        brightness_unit,
        number_text,
    )
    from astroviper.distributed_applications.reports.report_plots import (
        plot_source_spectral_indices,
    )

    if not len(places):
        return "The true sky has no bright compact source."
    label = comparison.stokes[comparison.first_plane]
    known, restored = at_sources[:2, 0], at_sources[:2, 1]
    index = SpectralIndex(
        list(restored),
        comparison.noise_model,
        label,
        comparison.corrected,
        tuple(places.T),
    )
    if index.why_unknown:
        return index.why_unknown
    given = np.isfinite(index.value)
    true, flux = known[1, given] / known[0, given], known[0, given]
    value, error, places = index.value[given], index.error[given], places[given]
    subtitle = f"{plane_name(label)}. {comparison.restored_name}."
    if len(places) >= 3:
        document.figure(
            plot_source_spectral_indices(
                flux,
                true,
                value,
                error,
                f"Spectral index of the {len(places)} brightest compact sources of the "
                "true sky",
                subtitle,
                "Bars: one standard deviation from the noise of the image. Dashed: the "
                "true spectral index.",
            ),
            "true_sky_comparison_sources_spectral_index",
        )
    factor, unit = brightness_unit(flux[0], "Jy")
    angle, angle_factor = angle_unit(comparison.beam_width(0), beam=True)
    listed = slice(0, MAX_LISTED_SOURCES)
    pixels = tuple(places[listed].T)
    document.table(
        pd.DataFrame(
            {
                f"to the east ({angle})": comparison.l[pixels[0]] * angle_factor,
                f"to the north ({angle})": comparison.m[pixels[1]] * angle_factor,
                f"true flux ({unit})": flux[listed] * factor,
                "true index": [number_text(x, 3) for x in true[listed]],
                "index of the image": [
                    with_noise(*number)
                    for number in zip(value[listed], error[listed], strict=True)
                ],
                "difference / error": ((value - true) / error)[listed],
            },
            index=pd.RangeIndex(1, len(pixels[0]) + 1, name="source"),
        ),
        caption="The spectral index of the brightest compact sources of the true sky, "
        f"{_WHERE}. {subtitle}",
    )
    return ""
