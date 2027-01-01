"""The sections of a report that only a continuum image has: its spectral index, and its
Taylor terms and its spectral index against those of the known sky."""

from __future__ import annotations

import numpy as np

from astroviper.distributed_applications.imaging.reports_generation.known_sky_report import (
    BRIGHT_TIMES_NOISE,
    MAX_BEAMS_IN_IMAGE,
    MAX_LISTED_SOURCES,
    part_of_view,
    smallest_value,
    text_on_the_noise,
)
from astroviper.distributed_applications.imaging.reports_generation.run_images import (
    plane_name,
    rms,
    sentence,
    times_noise_text,
)
from astroviper.distributed_applications.imaging.reports_generation.taylor_images import (
    INDEX_TIMES_NOISE,
    LARGEST_INDEX_ERROR,
    spectral_index,
    true_spectral_index,
)

# What the spectral index is and where it is given, for the texts and the figures.
_WHERE = (
    f"where Taylor term 0 is brighter than {INDEX_TIMES_NOISE:g} times its noise and the "
    f"error of the index is not above {LARGEST_INDEX_ERROR:g}"
)


def _has_local_fit(channels):
    """Only images made with antenna beam models carry a local normalization."""
    return getattr(channels, "normalization", None) is not None


def _where(channels):
    if _has_local_fit(channels):
        return "where the Stokes I fit converged with at least two terms and term 0 exceeds five times its local noise"
    return _WHERE


def add_wide_field_terms(document, result, run_input):
    """The measured fit of a continuum image made with antenna beam models."""
    import pandas as pd
    from scipy.constants import speed_of_light

    terms = result["taylor_terms"]
    norm = result["taylor_normalization_xds"]
    document.subsection("Taylor terms and fit to the visibilities")
    document.text(
        f"The reference frequency is {terms['reference_frequency'] / 1e9:.7g} GHz. "
        f"The fitted spectrum is {terms['equation']}. "
        "The mean frequency of the data and the local antenna responses set the weight "
        "of each channel. The residual images show the solution of the local equations. "
        "The stored SKY_RESIDUAL contains their right hand sides."
    )
    document.text("N_TAYLOR_TERMS gives " + terms["N_TAYLOR_TERMS"] + ".")
    regions = terms.get("regions")
    if regions:
        document.text(
            f"The model update used {regions['n_psf_region']} regions with separate "
            f"point spread functions. The requested width was "
            f"{np.degrees(regions['psf_region_size']) * 60:.4g} arcmin."
        )
    for warning in result.get("warnings", ()):
        document.note(warning)

    fit = result["chi_squared_xds"]
    counts = fit.N_VALID.values
    normalized = np.divide(
        fit.CHI_SQUARED.values,
        2.0 * counts,
        out=np.full(counts.shape, np.nan),
        where=counts > 0,
    )
    document.table(
        pd.DataFrame(
            {
                "mean frequency (GHz)": norm.MEAN_FREQUENCY.values / 1e9,
                "valid samples": counts[-1],
                "first fit": normalized[0],
                "last fit": normalized[-1],
            }
        ),
        caption="Chi squared divided by twice the number of valid complex samples. "
        "The expected value is one for noise alone with inverse variance weights. "
        "A channel with no valid sample has no fit.",
    )
    rows = []
    for key, plane in result.get("deconvolution", {}).items():
        for update, fluxes in enumerate(plane.get("model_flux", ())):
            for term, flux in enumerate(np.atleast_1d(fluxes)):
                rows.append(
                    {
                        "update": update + 1,
                        "Stokes": norm.polarization.values[key.pol],
                        "term": term,
                        "pixels": plane["n_component_pixels"][update],
                        "flux (Jy)": flux,
                        "positive (Jy)": np.ravel(plane["model_flux_positive"][update])[
                            term
                        ],
                        "negative (Jy)": np.ravel(plane["model_flux_negative"][update])[
                            term
                        ],
                    }
                )
    if rows:
        with document.fold("Model flux by Taylor term"):
            document.table(
                pd.DataFrame(rows).set_index(["update", "Stokes", "term"]),
                caption="The component pixels are counted once across all terms. The shared "
                "convergence figures show the flux of term 0 and the fit over all channels.",
            )
    if terms["n_taylor_terms"] < 2:
        return
    document.note(
        "ALPHA_ERROR accounts for image noise alone. Deconvolution and missing short "
        "baselines can dominate the uncertainty for extended emission. Treat the "
        "index with caution below 3% of the peak intensity."
    )
    if run_input is not None and np.isfinite(run_input.shortest_baseline):
        highest = norm.MEAN_FREQUENCY.values[counts[-1] > 0].max()
        baseline = run_input.shortest_baseline * highest / speed_of_light
        if baseline > 0:
            document.text(
                f"At {highest / 1e9:.5g} GHz the shortest sampled projected baseline of "
                f"the input corresponds to {baseline:.4g} wavelengths. Emission wider "
                f"than roughly {np.degrees(0.5 / baseline) * 3600:.3g} arcsec may have "
                "an artificially steep spectrum. The actual coverage varies by channel."
            )


def spectral_index_rows(images, sources):
    """The spectral index of the brightest source, for the table of
    :func:`~astroviper.distributed_applications.imaging.reports_generation.summary_report.add_summary`.

    Parameters
    ----------
    images : RunImages
    sources : Sources or None
    """
    index = images.spectral_index
    if index is None or sources is None or not len(sources.places):
        return []
    if index.why_unknown:
        text = "not known: its error is too large"
    else:
        ((text,),) = index_columns(index, sources.places[:1]).values()
        if not index.is_of_sky:
            text += ", of the sky times the primary beam"
    return [("Spectral index of the brightest source", text)]


def index_columns(index, places):
    """A spectral index at the pixels ``places [n, 2]``: a column for the table of the
    sources, ``{name: texts}``.

    Parameters
    ----------
    index : SpectralIndex
        Of the whole image.
    places : numpy.ndarray of int, [n, 2]
    """
    from astroviper.distributed_applications.imaging.reports_generation.imaging_report import (
        with_noise,
    )

    pixels = tuple(np.asarray(places).T)
    numbers = zip(index.value[pixels], index.error[pixels], strict=True)
    return {index.name: [with_noise(*number) for number in numbers]}


def _text_on_the_error(images):
    """What the error of a spectral index leaves out, sentences."""
    text = (
        "Its error is one standard deviation from the noise of the image alone, without "
        "those of the calibration and of the primary beam."
    )
    channels = images.noise_model.channels
    if channels.continuum_mode == "mfs" and images.spectral_index.is_of_sky:
        text += (
            " The error does not hold the error of the division by the primary beam: the "
            "quotient of two fitted polynomials is not exact away from the centre of the "
            "primary beam."
        )
    if images.has_own_noise(0):
        text += (
            " The restoring beam is larger than that of the data: what the Taylor terms "
            "leave of a spectrum adds an error that is not in this one; more Taylor terms "
            "make it smaller."
        )
    return text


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
    channels = images.noise_model.channels
    is_mfs = channels.continuum_mode == "mfs"
    is_divided = is_mfs and index.is_of_sky and not images.corrected
    text = (
        "The spectral index is the slope over the band: that of the straight line through "
        "the logarithm of the brightness against that of the frequency, with the "
        "brightness that the Taylor terms of the restored image give at the frequencies "
        f"of the {np.count_nonzero(channels.has_weight)} channels"
    )
    if not index.is_of_sky:
        text += (
            ". This image is not corrected for the primary beam, and the run did not keep "
            "its polynomial (primary_beam_taylor): the index is that of the sky times the "
            "primary beam, and falls with the distance from the centre"
        )
    elif is_divided:
        text += ". The terms are divided by the polynomial of the primary beam"
    if _has_local_fit(channels):
        text = (
            "ALPHA is the power law index of Stokes I at the reference frequency. "
            "The fit uses the local Taylor weights and includes curvature with at least three terms"
        )
    document.text(
        f"{text}. It is given {_where(channels)}. {_text_on_the_error(images)}"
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
    drawn, title = index.value, "Spectral index"
    text = f"{sentence(index.name)} over the band."
    if _has_local_fit(channels):
        title = "ALPHA"
        text = "The index at the reference frequency. ALPHA_ERROR excludes deconvolution errors."
    elif "ALPHA" in images.images and not is_divided:
        # That of the store, at the pixels where the index is given.
        drawn = (
            images.images["ALPHA"].sel(polarization=label).transpose("l", "m").values
        )
        drawn = np.where(np.isfinite(index.value), drawn, np.nan)
        title += " (ALPHA)"
        text = _text_on_alpha(drawn, index.value, sources.places[0])
    parts = [
        [plane[region["l"], region["m"]] for plane in (drawn, index.error)]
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
            _index_panel(part[0], title, limits[0], "Spectral index"),
            _index_panel(part[1], "Error of the index", limits[1], signed=False),
        ]
    n_more = len(sources.places) - len(shown)
    document.figure(
        plot_sources(
            shown,
            "The spectral index of the brightest sources",
            f"{plane_name(label)}. {images.restored_name}.",
            f"{text} It is given {_where(channels)}. This error is that of the noise alone."
            + (f" {n_more} more sources are in the table." if n_more > 0 else ""),
            beam=images.beam(0),
        ),
        "spectral_index_of_the_sources",
    )


def _text_on_alpha(alpha, index, place):
    """What the image ``ALPHA`` of the store shows, with its value and that of the ``index``
    over the band at the ``place`` (l, m) of a source."""
    from astroviper.distributed_applications.reports.figure_style import number_text

    text = (
        "Spectral index: the image ALPHA of the store, Taylor term 1 / Taylor term 0. This "
        "is the slope at the reference frequency alone, where a polynomial with few terms "
        "is not a power law"
    )
    values = [plane[tuple(place)] for plane in (alpha, index)]
    if np.isfinite(values).all():
        at_reference, over_band = (number_text(value, 3) for value in values)
        text += (
            f": at the brightest source it is {at_reference}, and the index over the band "
            f"{over_band}"
        )
    return f"{text}."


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


def add_known_taylor_terms(document, comparison, views, sources, numbers):
    """The Taylor terms from 1 on and the spectral index of an image against those of the
    known sky, in the total intensity.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    comparison : KnownTaylorTerms
    views : list of View
        The parts of the image that have figures of Taylor term 0.
    sources : numpy.ndarray, [n_source, 2]
        The pixels of the brightest compact sources of the known sky.
    numbers : numpy.ndarray of int, [n_source]
        Their numbers in the tables.
    """
    if comparison.n_channels == 1:
        return
    if not comparison.is_bright(0):
        document.note(
            "The other Taylor terms and the spectral index are not compared: the true sky "
            f"is fainter than {times_noise_text(BRIGHT_TIMES_NOISE)}."
        )
        return
    views = [view for view in views if view.name != "_largest_error"]
    parts, plates, at_sources = _parts_of_the_terms(comparison, views, sources)
    others = " and ".join(str(term) for term in range(1, comparison.n_channels))
    title = f"Taylor term{'s' if comparison.n_channels > 2 else ''} {others}"
    document.subsection(title)
    for view, terms, notes in zip(views, parts, plates, strict=True):
        document.figure(
            _draw_known_terms(comparison, view, terms, notes, title),
            f"true_sky_comparison{view.name}_taylor_terms",
        )
    _add_table_of_the_terms(document, comparison)
    if comparison.noise_model is None:
        return
    document.subsection("The spectral index against the true one")
    is_mfs = comparison.channels.continuum_mode == "mfs"
    has_polynomial = comparison.noise_model.beam_polynomial() is not None
    text = (
        "The spectral index is the slope over the band, at the same channels for the "
        "Taylor terms of the image and for those of the true sky with the beam"
    )
    if is_mfs and not comparison.corrected:
        text += (
            ", both divided by the polynomial of the primary beam"
            if has_polynomial
            else ". Both indices are those of the sky times the primary beam"
        )
    if _has_local_fit(comparison.channels):
        text = "Both indices use the local fit at the reference frequency"
    document.text(f"{text}. They are given {_where(comparison.channels)}.")
    why_unknown = []
    width = comparison.beam_width(0) / comparison.cell_size
    for view, terms in zip(views, parts, strict=True):
        length = max(axis.stop - axis.start for axis in view.region.values())
        # The sources of a wider image are too small for a map.
        if length <= MAX_BEAMS_IN_IMAGE * width:
            why_unknown.append(_add_known_index(document, comparison, view, terms))
    why_unknown.append(
        _add_index_of_sources(document, comparison, sources, numbers, at_sources)
    )
    if all(why_unknown):
        document.note(why_unknown[0])


def _parts_of_the_terms(comparison, views, sources):
    """The total intensity of all terms against the known sky.

    Returns
    -------
    parts : list of list of xarray.Dataset
        For each of the ``views`` the comparison ``(l, m)`` of each term.
    plates : list of list of _Plate
        What stands on the images of the errors.
    at_sources : numpy.ndarray, [n_terms, 2, n_source]
        The known sky and the restored image at the ``sources``.
    """
    label = comparison.stokes[comparison.first_plane]
    parts, plates, at_sources = [[] for _ in views], [[] for _ in views], []
    for term in range(comparison.n_channels):
        planes = comparison.compare(term, [label])
        for view, terms, notes in zip(views, parts, plates, strict=True):
            part, _, found, _ = part_of_view(comparison, planes, term, view)
            terms.append(part.isel(polarization=0).copy(deep=True))
            notes.append(found[label])
        at_sources.append(
            [
                planes[name].values[(0, *sources.T)].astype(np.float64)
                for name in ("KNOWN_SKY", "RESTORED")
            ]
        )
    return parts, plates, np.array(at_sources)


def _draw_known_terms(comparison, view, terms, plates, title):
    """The figure of the Taylor terms from 1 on in a view, a row for each of them, with
    the ``plates`` of all terms."""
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
        of_colors = comparison.noise_of_colors(term, [label])
        if of_colors["has_noise"]:
            noise = comparison.noise_of(term, [label])
            noise = noise.isel(view.region) if np.ndim(noise) else noise
            of_colors["noise"] = smallest_value(noise)
        relative_noise = comparison.relative_noise(term)
        if relative_noise is not None:
            relative_noise = relative_noise.isel(view.region).values
        rows.append(
            {
                "name": f"Taylor term {term}",
                "known_sky": part["KNOWN_SKY"].where(part["COMPARED"]).values,
                "restored": part["RESTORED"].where(part["COMPARED"]).values,
                "error": part["ERROR"].values,
                "signed": True,
                "stretch": "asinh",
                **of_colors,
                "at_least": max(0.01 * peak, 10.0 * (of_colors["noise"] or 0.0)),
                "note": plates[term].text,
                "circle": plates[term].place,
                "relative_noise": relative_noise,
            }
        )
    factor, unit = brightness_unit(peak)
    where = "" if view.peak is None else " in this source"
    what = "The restored image" if not view.name else view.title
    texts = [
        "Taylor term 1 is the brightness at the reference frequency times the spectral "
        "index. F = (restored image \N{MINUS SIGN} true sky with the beam) / peak; the "
        "peak is the largest value of the true sky with the beam in Taylor term 0"
        f"{where}, {number_text(peak * factor, 3)} {unit}."
    ]
    if any(row["circle"] is not None for row in rows):
        texts.append(
            "Circle: the " + ("source." if view.is_source else "largest error.")
        )
    texts.append(text_on_the_noise(comparison, range(1, len(terms)), [label]))
    if len(rows) > 1:
        texts.append("Each row has scales of its own.")
    return plot_known_sky_comparison(
        rows,
        terms[0]["l"].values,
        terms[0]["m"].values,
        f"{what} against the true sky: {title}",
        f"{plane_name(label)}, reference frequency "
        f"{comparison.frequency[0] / 1e9:.6g} GHz. {comparison.restored_name}.",
        " ".join(filter(None, texts)),
        comparison.beam(0),
        comparison.why_not_compared(0, terms[0], view.brighter),
        one_scale=False,
        whole_frame=comparison.frame,
    )


def _add_table_of_the_terms(document, comparison):
    """The errors of all Taylor terms and all Stokes planes."""
    import pandas as pd

    from astroviper.distributed_applications.reports.figure_style import part_unit

    statistics = comparison.statistics.sel(polarization=comparison.stokes)
    statistics = statistics.transpose("taylor_term", "polarization", ...)
    columns = {
        "largest error": statistics["LARGEST_ERROR"].values,
        "rms of F": statistics["RMS_ERROR"].values,
        "noise / peak": statistics["NOISE"].values / statistics["PEAK"].values[:, None],
    }
    if "LARGEST_MODEL_ERROR" in statistics:
        columns["model alone, largest error"] = statistics["LARGEST_MODEL_ERROR"].values
        columns["model alone, rms error"] = statistics["RMS_MODEL_ERROR"].values
    factor, unit = part_unit(float(np.nanmax(columns["largest error"])))
    columns = {f"{name} ({unit})": factor * part for name, part in columns.items()}
    times_noise = statistics["LARGEST_ERROR_TIMES_NOISE"].values
    columns = {"largest error / noise": times_noise, **columns}
    text = (
        "The errors of all Taylor terms, as parts of the peak of the total intensity of "
        "Taylor term 0, of all compared pixels of the image. The largest error is the "
        "largest one that is no peak of the noise at its place, or without one the largest "
        "multiple of the noise."
    )
    document.table(
        pd.DataFrame(
            {
                name: values.ravel()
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
        [part[name].where(part["COMPARED"]).values for part in terms]
        for name in ("RESTORED", "KNOWN_SKY")
    )
    label = comparison.stokes[comparison.first_plane]
    noise, pixels = comparison.noise_model, tuple(view.region.values())
    index = spectral_index(restored, noise, label, comparison.corrected, pixels)
    if index.why_unknown:
        return index.why_unknown
    true = true_spectral_index(known, noise, comparison.corrected, pixels)
    true = np.where(np.isfinite(index.value), true, np.nan)
    difference = index.value - true
    limit = _scale_of([true, index.value])
    times = (
        f"{number_text(rms(difference / index.error), 2)}\N{NO-BREAK SPACE}"
        "\N{MULTIPLICATION SIGN} its error"
    )
    note = f"rms {number_text(rms(difference), 2)} = {times}"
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
                    note=note,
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
            f"The index is given {_where(comparison.channels)}. Its error is that from the noise alone.",
            comparison.beam(0),
        ),
        f"true_sky_comparison{view.name}_spectral_index",
    )
    return ""


def _add_index_of_sources(document, comparison, places, numbers, at_sources):
    """The spectral index of the brightest compact sources of the known sky at their
    ``places [n_source, 2]`` and with their ``numbers``, with the values ``at_sources`` of
    :func:`_parts_of_the_terms`; returns why there is none, or an empty text."""
    import pandas as pd

    from astroviper.distributed_applications.imaging.reports_generation.imaging_report import (
        with_noise,
    )
    from astroviper.distributed_applications.reports.figure_style import (
        columns_in_one_unit,
        sky_frame,
    )
    from astroviper.distributed_applications.reports.report_plots import (
        plot_source_spectral_indices,
    )

    if not len(places):
        return "The true sky has no bright compact source."
    label = comparison.stokes[comparison.first_plane]
    known, restored = at_sources[:, 0], at_sources[:, 1]
    noise, pixels = comparison.noise_model, tuple(places.T)
    index = spectral_index(restored, noise, label, comparison.corrected, pixels)
    if index.why_unknown:
        return index.why_unknown
    given = np.isfinite(index.value)
    true = true_spectral_index(known, noise, comparison.corrected, pixels)[given]
    flux = known[0, given]
    value, error, places = index.value[given], index.error[given], places[given]
    numbers = numbers[given]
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
    frame = sky_frame(comparison.l, comparison.m)
    # The brightest ones in the order of their numbers.
    listed = np.argsort(numbers[:MAX_LISTED_SOURCES])
    pixels = tuple(places[listed].T)
    document.table(
        pd.DataFrame(
            {
                f"to the east ({frame.unit})": comparison.l[pixels[0]] * frame.factor,
                f"to the north ({frame.unit})": comparison.m[pixels[1]] * frame.factor,
                **columns_in_one_unit({comparison.flux_name: flux[listed]}, "Jy"),
                "true index": [
                    f"{x + 0.0:.3f}".replace("-", "\N{MINUS SIGN}")
                    for x in np.round(true[listed], 3)
                ],
                "index of the image": [
                    with_noise(*number)
                    for number in zip(value[listed], error[listed], strict=True)
                ],
                "difference / error": ((value - true) / error)[listed],
            },
            index=pd.Index(numbers[listed], name="source"),
        ),
        caption="The spectral index of the brightest compact sources of the true sky, "
        f"{_where(comparison.channels)}. {subtitle}",
    )
    return ""
