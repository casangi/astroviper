"""Unit tests for the summary of a run
(astroviper.distributed_applications.imaging.reports_generation.summary_report)."""

import types

import numpy as np
import pytest

from astroviper.distributed_applications.imaging.reports_generation import (
    summary_report,
)
from astroviper.distributed_applications.imaging.reports_generation.restored_noise import (
    RestoredNoise,
)
from astroviper.distributed_applications.imaging.reports_generation.run_images import (
    RunImages,
)
from tests.utils.imaging_runs import (
    DIMS,
    LIMIT,
    NOISE,
    SIZE,
    SOURCES,
    images_of_a_run,
    primary_beam,
    report_of,
    squared_distance,
    statistics_of,
    summary_of,
)
from tests.utils.reports import RecordedReport


def _words(text):
    return text.replace("\N{NO-BREAK SPACE}", " ")


@pytest.mark.parametrize(
    "n_channels, fields, expected",
    [
        (1, ["3C 286"], "Image of 3C 286: one channel at 3 GHz"),
        (2, ["a", "b", "c"], "Image of a, b, c: 2 channels at 3 and 3.1 GHz"),
        (
            6,
            [f"field_{i}" for i in range(9)],
            "Image of 9 fields, field_0 to field_8: 6 channels from 3 to 3.5 GHz",
        ),
        (2, None, "Image: 2 channels at 3 and 3.1 GHz"),
    ],
)
def test_title_of_a_report(n_channels, fields, expected):
    images = report_of(images_of_a_run(n_channels)).images
    run_input = None if fields is None else types.SimpleNamespace(fields=fields)
    assert summary_report.title_of_report(images, run_input) == expected


@pytest.mark.parametrize("has_mask", [True, False])
def test_the_problems_stand_before_the_result(has_mask):
    """A source of which 30 % were left in the residual, outside of the clean mask."""
    place, brightness, width = SOURCES[1]
    xds = images_of_a_run(1)
    source = 0.5 ** (squared_distance(place) / (0.5 * width) ** 2)
    left = 0.3 * 0.8 * brightness[0] * primary_beam(np.sum(np.square(place)))
    xds["SKY_RESIDUAL"][0, 0, 0] += left * source
    if has_mask:
        mask = np.zeros(xds["SKY_RESIDUAL"].shape)
        mask[..., SIZE // 2 - 10 : SIZE // 2 + 10, SIZE // 2 - 10 : SIZE // 2 + 10] = 1
        xds["MASK"] = (DIMS, mask)
    run = report_of(xds)
    document = RecordedReport()
    run.add_summary(document)
    kinds = [name for name, *_ in document.calls]
    assert kinds == ["section", "problem", "problem", "text", "figure", "table"]
    largest, much = (_words(problem) for (problem,) in document.arguments("problem"))
    value = xds["SKY_RESIDUAL"].values[0, 0, 0].max()
    assert largest == (
        f"The residual is above 5.2 × the noise in 1 of 4 planes. Its largest value is "
        f"{1e3 * value:.3g} mJy per beam = {value / NOISE:.2g} × the noise in Stokes I, "
        "25 arcsec east and 20 arcsec south of the centre"
        f"{', outside of the clean mask' if has_mask else ''}: emission that was not "
        "deconvolved, or an error of the calibration."
    )
    assert much.startswith(
        "The residual still holds much of the flux of source 2 (30 % of I)."
    )
    ((result,),) = document.arguments("text")
    assert _words(result).startswith(
        "The noise of Stokes I is 100 µJy per beam before the correction for the primary "
        f"beam; the largest residual of all 4 planes is {value / NOISE:.2g} × the noise. "
        "The image is that of the data as they are"
    )
    # 12 mJy of all sources: they have 0.8 (1 + 0.05 + 4 x 0.02) Jy. The error is that of
    # the area of the sources, of 140 beams.
    text = _words(summary_of(document)["Left in the residual"])
    text = text.removeprefix("of the flux in the sources I ").replace("(", "")
    part, _, flux, _, error, unit = text.split()[:6]
    assert float(flux) == pytest.approx(12.0, abs=2 * float(error))
    assert 0.5 < float(error) < 1.5 and unit.startswith("mJy")
    assert float(part) == pytest.approx(1.2 / (0.8 * 1.13), abs=0.1)


def _with_a_residual_of(brightness, stokes="I"):
    """The images of a run with a pixel of this brightness in the residual of Stokes I, and
    its largest residual."""
    xds = images_of_a_run(1, stokes)
    xds["SKY_RESIDUAL"][0, 0, 0, 40, 50] = brightness
    xds["SKY_RESIDUAL"][0, 0, 1:] = 0.0
    images = report_of(xds).images
    return images, images.largest_residual(statistics_of(xds)["sky_residual"]["peak"])


@pytest.mark.parametrize(
    "is_inside, threshold, reason",
    [
        (True, 2e-3, "the run deconvolved down to its threshold, 2 mJy per beam, and"),
        (True, 5e-4, "emission that was not deconvolved, or an error of the"),
        (True, None, "emission that was not deconvolved, or an error of the"),
        (False, 2e-3, "emission that was not deconvolved, or an error of the"),
    ],
)
def test_why_the_largest_residual_was_left(is_inside, threshold, reason):
    """What is fainter than the threshold of the run inside of its mask is no error."""
    images, largest = _with_a_residual_of(10 * NOISE)
    mask = np.zeros((SIZE, SIZE), dtype=bool)
    mask[40, 50] = is_inside
    problems = summary_report.residual_problems(
        images, None, largest, lambda *_: mask, threshold
    )
    (problem,) = map(_words, problems)
    assert problem.startswith("The residual is above 5 × the noise. Its largest value")
    place = "inside" if is_inside else "outside"
    assert f", {place} of the clean mask: {reason} " in problem


def test_first_sentences_on_data_without_noise():
    """No limit of the noise, but the threshold of the run, tells a residual that is too
    large."""
    images, largest = _with_a_residual_of(10 * NOISE, "IV")
    images.is_simulated = True
    text = summary_report.noise_sentence(images, 0, largest, 2e-3)
    assert _words(text) == (
        "The data were simulated without noise. What the deconvolution left in the "
        "residual, called noise below, has an rms of 100 µJy per beam in Stokes I; the "
        "largest residual of all 2 planes is 1 mJy per beam, the threshold of the run "
        "2 mJy per beam."
    )
    assert summary_report.residual_problems(images, None, largest, None, 2e-3) == []
    problems = summary_report.residual_problems(images, None, largest, None, 5e-4)
    (problem,) = map(_words, problems)
    assert problem.startswith(
        "The largest value of the residual is 1 mJy per beam, 2 times the threshold of the "
        "run, in Stokes I, "
    )


def test_planes_without_a_source():
    """The largest value of a plane with nothing but noise is no peak of the image. A value
    that is much smaller than those of the other planes has a unit of its own."""
    sources = [(place, (b[0], b[1], 0, 0), width) for place, b, width in SOURCES]
    document = RecordedReport()
    run = report_of(images_of_a_run(1, sources=sources))
    run.statistics["sky_residual"]["sensitivity"][..., 3] = 4e-10
    run.add_summary(document)
    of_weights = _words(summary_of(document)["Noise that the weights give"])
    assert of_weights == "I 80, Q 80, U 80 µJy per beam, V 400 pJy per beam"
    peaks = _words(summary_of(document)["Peak of the image"])
    assert peaks.startswith("I ") and ", Q " in peaks
    assert peaks.endswith(
        "; no source above 5.2 × the noise in Stokes U and V; corrected for the primary "
        "beam"
    )


def test_the_result_without_a_known_noise_of_the_restored_image():
    """A run got a restoring beam and did not keep the fit of its point spread function: the
    noise of its restored image is not known, and that of the residual tells what is a source.
    The flux in them is that of a run that kept it, and Stokes V has no source."""
    sources = [(place, (*b[:3], 0.0), width) for place, b, width in SOURCES]
    xds = images_of_a_run(1, sources=sources)
    fits = "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"
    xds[fits] = xds[fits].copy()
    xds[fits][..., :2] *= 0.8
    levels = xds["SKY_RESIDUAL"].isel(l=0, m=0, drop=True) * 0.0 + NOISE

    flux = []
    for kept in (xds, xds.drop_vars(fits)):
        restored_noise = RestoredNoise(
            kept,
            xds["BEAM_FIT_PARAMS_SKY_RESTORED"].values[0, 0, 0],
            fft_backend="scipy",
            processing_function_threads=1,
        )
        images = RunImages(
            kept, primary_beam_limit=LIMIT, noise=levels, restored_noise=restored_noise
        )
        rows = dict(summary_report.result_rows(images, 0, statistics_of(xds)))
        assert "where no source is" not in rows["Flux of the model"]
        flux.append([part.on_the_sky for part in images.model_in_sources(0).values()])
    np.testing.assert_allclose(flux[1], flux[0], rtol=0.02)
    assert min(np.abs(flux[0][:3])) > 0.02
    assert "not known" in rows["Noise of the restored image"]
    no_source = "no source above 5.2 × the noise of the residual in Stokes V"
    assert no_source in _words(rows["Peak of the image"])


@pytest.mark.parametrize(
    "first, length, expected",
    [
        # 2017-09-29 21:33 UTC
        (1506720780.0, 21780.0, "2017-09-29 21:33 to 2017-09-30 03:36 UTC, 6.05 hours"),
        (1506720780.0, 1338.0, "2017-09-29 21:33 to 21:55 UTC, 22.3 minutes"),
        (1506720780.0, 10.0, "2017-09-29 21:33 UTC"),
        (1506720780.0, 3e6, "2017-09-29 21:33 to 2017-11-03 14:53 UTC, 34.7 days"),
        (1506720780.0, 1e8, "2017-09-29 21:33 to 2020-11-30 07:19 UTC, 3.17 years"),
    ],
)
def test_times_in_words(first, length, expected):
    assert summary_report.time_range_text(first, first + length) == expected


@pytest.mark.parametrize(
    "used, expected",
    [
        (6_988_800, "all 6,988,800 visibilities"),
        (5_517_989, "79.0 % of the 6,988,800 visibilities; the others are flagged"),
        (6_988_799, "99.9 % of the 6,988,800 visibilities; the others are flagged"),
        (None, None),  # not counted
    ],
)
def test_what_was_observed_and_used(used, expected):
    """The time from the first to the last integration is not that on the source."""
    observed = types.SimpleNamespace(
        telescope="VLA",
        n_antennas=26,
        fields=["J1506+8319"],
        time_range=(1506720780.0, 1506742580.0),
        time_on_source=774.0,
        n_integrations=84,
        n_samples=84 * 325 * 256,
        spectral_windows=[(1.973e9, 4.013e9, 256, 8e6)],
    )
    images = report_of(images_of_a_run(1, "I")).images
    rows = dict(summary_report.imaged_rows(images, observed, used))
    assert rows["Time"] == (
        "2017-09-29 21:33 to 2017-09-30 03:36 UTC, 12.9 minutes on the source in 84 "
        "integrations"
    )
    assert _words(rows["Data used"]).startswith(expected or "")
    assert bool(rows["Data used"]) == (expected is not None)
