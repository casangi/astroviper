"""The sections of the report of an imaging run in the order that all applications share:
the results first, the technique last."""

from __future__ import annotations

import functools
import os

import numpy as np

from astroviper.distributed_applications.imaging.reports_generation import (
    convergence_report,
    imaging_report,
    known_sky_report,
    method_report,
    mosaic_report,
    point_source_report,
    summary_report,
    taylor_images,
    taylor_term_report,
)
from astroviper.distributed_applications.imaging.reports_generation.input_report import (
    add_input,
    read_input,
)
from astroviper.distributed_applications.imaging.reports_generation.run_images import (
    find_sources,
)
from astroviper.distributed_applications.reports.report import (
    add_kernels_section,
    add_parameters_section,
    add_processing_section,
    file_name,
    guarded,
)


def _without_large_planes_left(method):
    """A method of :class:`RunReport` after which no large plane of an image stays in
    memory."""

    @functools.wraps(method)
    def section(run, *args, **kwargs):
        try:
            return method(run, *args, **kwargs)
        finally:
            for images in filter(None, (run.images, run.comparison)):
                images.release_large_planes()

    return section


class RunReport:
    """The report of an imaging run: what its sections share, and the sections.

    An application makes it with its images and calls the methods ``add_...`` in the order
    in which they stand here. A section that fails is noted in the report, which keeps its
    other sections. It is a class because the opened stores of the run and what one section
    finds in them for the next belong together. The planes of a large image stay in memory
    only until the end of a section.

    Parameters
    ----------
    return_dict : dict
        Of the run.
    parameters : dict or None
        The arguments of the run.
    images : astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages
        Those of a mosaic get their phase centres from ``return_dict["phase_centers"]``
        (:mod:`~astroviper.distributed_applications.imaging.reports_generation.mosaic_report`).
    given_beam : array_like, [3], optional
        The restoring beam that the caller of the run gave, in radians.
    statistics : dict, optional
        The statistics of the images; those of the ``return_dict`` by default.

    Attributes
    ----------
    channel : int
        The channel with the most flux: that of the known sky, else that of the model.
    sources : astroviper.distributed_applications.imaging.reports_generation.run_images.Sources or None
        The brightest sources of this channel.
    comparison : astroviper.distributed_applications.imaging.reports_generation.known_sky_report.KnownSkyComparison or None
    run_input : astroviper.distributed_applications.imaging.reports_generation.input_report.RunInput or None
    problems : dict
        What went wrong before the report was open, ``{section: note}``.
    """

    def __init__(
        self, return_dict, parameters, images, given_beam=None, statistics=None
    ):
        self.return_dict = return_dict
        self.parameters = parameters
        self.images = images
        self.given_beam = given_beam
        if statistics is None:
            statistics = return_dict.get("image_statistics") or {}
        self.statistics = statistics
        self.grid = method_report.grid_of_run(parameters)
        self.channel = 0
        if images.axis == "frequency":
            self.channel = images.channel_with_the_most(self.flux_of_the_channels())
        self.sources = self.comparison = self.run_input = None
        self._sources_are_sought = False
        self.problems = {}
        self._find_phase_centers()

    def _find_phase_centers(self):
        """Find the phase centres of a mosaic in its image."""
        phase_centers = self.return_dict.get("phase_centers")
        if phase_centers is None:
            return
        try:
            self.images.phase_centers = mosaic_report.phase_centers_in_image(
                phase_centers, self.images
            )
        except Exception as error:
            self.problems["phase centres"] = (
                f"The phase centres could not be found in the image: {error!r}"
            )

    @property
    def turned_to_north(self):
        """Whether the run restored Q and U relative to the axis ``m`` of its image and then
        turned them to north at each pixel, as one with beam models of the antennas does."""
        return self.return_dict.get("measurement_equation") is not None

    def flux_of_the_channels(self):
        """The flux of the model in each channel (Jy), or else the brightest pixel of
        another image (Jy/beam); 0 if the statistics have neither."""
        images = self.images
        first = {"time": 0, "polarization": images.first_plane}
        brightest = "peak" if images.first_is_signed else "max"
        values = np.zeros(images.n_channels)
        for name, statistic in (
            ("sky_model", "sum"),
            ("sky_restored", brightest),
            ("sky_residual", brightest),
        ):
            found = self.statistics.get(name)
            if found is None or statistic not in found:
                continue
            values = np.atleast_1d(found[statistic].isel(first).values)
            if name == "sky_model" and images.max_listed_sources:
                # The statistics are those of the pixels. The listed sources count with their
                # flux on the sky: the primary beam of all channels would have to be read.
                values = values + images.flux_of_listed_sources
            if np.nanmax(np.abs(values), initial=0.0) > 0:
                break
        return values

    @_without_large_planes_left
    def compare_with(
        self,
        known_sky_image,
        fft_backend,
        processing_function_threads,
        continuum_channels=None,
    ):
        """Compare the images with a known sky
        (:class:`~astroviper.distributed_applications.imaging.reports_generation.known_sky_report.KnownSkyComparison`),
        Taylor terms with those of the sky at the ``continuum_channels``
        (:class:`~astroviper.distributed_applications.imaging.reports_generation.taylor_images.KnownTaylorTerms`).

        Parameters
        ----------
        known_sky_image : str
            Path of the image of the known sky.
        fft_backend : {"numpy", "scipy", "pyfftw"}
        processing_function_threads : int
            Threads of the FFTs.
        continuum_channels : ContinuumChannels, optional
        """
        images = self.images
        options = {
            "primary_beam_limit": images.primary_beam_limit,
            **images.noise_options,
            "turned_to_north": self.turned_to_north,
            "fft_backend": fft_backend,
            "processing_function_threads": processing_function_threads,
        }
        try:
            if continuum_channels is None:
                self.comparison = known_sky_report.KnownSkyComparison(
                    images.img_xds, known_sky_image, **options
                )
            else:
                self.comparison = taylor_images.KnownTaylorTerms(
                    images.img_xds, known_sky_image, continuum_channels, **options
                )
        except Exception as error:
            self.problems["comparison"] = (
                f"The comparison with the true sky could not be made: {error!r}"
            )
            return
        if self.comparison.statistics is not None:
            self.channel = self.comparison.brightest
            images.is_simulated = True

    def read_input(self):
        """Read what the report tells of the input."""
        ps_store = (self.parameters or {}).get("ps_store")
        if ps_store is not None and not os.path.isdir(ps_store):
            self.problems["input"] = (
                f"The input {file_name(ps_store)} is not there any more."
            )
            return
        try:
            self.run_input = read_input(self.parameters)
        except Exception as error:
            self.problems["input"] = f"The input could not be read: {error!r}"

    @property
    def title(self):
        """The title of the report: what was imaged."""
        return summary_report.title_of_report(self.images, self.run_input)

    @_without_large_planes_left
    def add_summary(self, document):
        """The summary: the problems and the result in a few sentences, a picture, and a
        table in words.

        Parameters
        ----------
        document : Report
        """
        guarded(document, "The search for sources", lambda _: self._find_sources())
        guarded(document, "The summary", self._add_summary)

    def _find_sources(self):
        """Find the brightest sources of the channel, once."""
        if not self._sources_are_sought:
            self._sources_are_sought = True
            self.sources = find_sources(self.images, self.channel)

    def _problems_and_sentences(self, _):
        """The problems of the run, the gravest ones first, and its result in a few
        sentences."""
        images, return_dict = self.images, self.return_dict
        peaks = (self.statistics.get("sky_residual") or {}).get("peak")
        largest = images.largest_residual(peaks)
        threshold = None
        if largest is not None:
            threshold = convergence_report.threshold_of_plane(
                self.parameters, images, largest.channel, largest.stokes
            )

        def mask(channel, label):
            plane, _ = convergence_report.clean_mask(
                self.parameters, images, channel, label
            )
            return plane

        problems = [
            convergence_report.open_planes_problem(return_dict, images),
            *summary_report.residual_problems(
                images, self.sources, largest, mask, threshold
            ),
            imaging_report.few_pixels_problem(images),
            images.text_on_much_noise(),
            images.text_on_little_noise(),
        ]
        sentences = [
            summary_report.noise_sentence(images, self.channel, largest, threshold),
            convergence_report.deconvolution_sentence(
                return_dict, self.parameters, images
            ),
        ]
        if self.comparison is not None:
            fluxes, is_problem = known_sky_report.text_on_the_fluxes(self.comparison)
            problems[1:1] = [
                known_sky_report.invented_flux_problem(self.comparison),
                fluxes if is_problem else "",
            ]
            sentences[1:1] = [
                known_sky_report.known_sky_sentence(self.comparison),
                "" if is_problem else fluxes,
                known_sky_report.text_on_far_planes(self.comparison),
            ]
        return list(filter(None, problems)), sentences

    def rows(self):
        """What was imaged, with which result and how much work, how, and which effects of
        the instrument were corrected, in words.

        Returns
        -------
        dict
            ``{group: [(quantity, text), ...]}`` with the groups ``"What"``, ``"Result"``,
            ``"True sky"`` after a comparison, ``"Work"``, and with the arguments of the run
            ``"How"`` and ``"Corrections"``. The text is empty where it is not known.
        """
        images, parameters = self.images, self.parameters or {}
        self._find_sources()
        n_samples_used = method_report.n_samples_used(self.return_dict)
        rows = {
            "What": summary_report.imaged_rows(images, self.run_input, n_samples_used),
            "Result": summary_report.result_rows(
                images,
                self.channel,
                self.statistics,
                self.sources,
                self.given_beam is not None,
            )
            + taylor_term_report.spectral_index_rows(images, self.sources)
            + point_source_report.listed_source_rows(images, self.channel),
        }
        if self.comparison is not None:
            rows["True sky"] = known_sky_report.known_sky_rows(self.comparison)
        rows["Work"] = convergence_report.work_rows(self.return_dict, images)
        if self.parameters is not None:
            rows["How"] = method_report.method_rows(
                images, parameters, bool(self.return_dict.get("deconvolution"))
            )
            rows["Corrections"] = method_report.correction_rows(
                images,
                parameters,
                self.grid,
                self.return_dict.get("measurement_equation"),
                self.run_input,
            )
        return rows

    def _add_summary(self, document):
        images = self.images
        problems, sentences = guarded(
            document, "The first sentences", self._problems_and_sentences
        ) or ([], [])
        rows = self.rows()
        summary_report.add_summary(
            document,
            images,
            self.channel,
            self.sources,
            rows,
            summary_report.name_of_the_image(images, self.run_input),
            problems,
            sentences,
        )
        if "Corrections" in rows:
            document.text(method_report.NOT_CORRECTED)

    @_without_large_planes_left
    def add_comparison(self, document):
        """The comparison with the known sky, if there is one.

        Parameters
        ----------
        document : Report
        """
        if "comparison" in self.problems:
            document.section("Comparison with the true sky")
            document.note(self.problems["comparison"])
        if self.comparison is None:
            return
        shortest = (
            np.nan if self.run_input is None else self.run_input.shortest_baseline
        )
        guarded(
            document,
            "The comparison with the true sky",
            known_sky_report.add_known_sky_comparison,
            self.comparison,
            shortest if np.isfinite(shortest) else None,
            self.sources,
        )

    @_without_large_planes_left
    def add_images(self, document):
        """The images and the brightest sources.

        Parameters
        ----------
        document : Report
        """
        images = self.images
        imaging_report.add_images(document, images, self.channel, self.sources)
        if "phase centres" in self.problems:
            document.note(self.problems["phase centres"])
        if (
            self.sources is not None
            and len(self.sources.places)
            and images.axis == "frequency"
            and images.n_channels > 1
        ):
            guarded(
                document,
                "The spectra of the sources",
                imaging_report.add_spectra_of_sources,
                images,
                self.sources,
            )

    @_without_large_planes_left
    def add_quality(self, document):
        """The noise, the point spread function, the beams, the coverage of the uv plane
        and the statistics of the images.

        Parameters
        ----------
        document : Report
        """
        document.section("Quality of the images")
        images, channel = self.images, self.channel
        of_mosaic = []
        if images.phase_centers is not None:
            of_mosaic = [
                (
                    "The map of the noise",
                    mosaic_report.add_noise_map,
                    images,
                    channel,
                    self.statistics,
                )
            ]
        for title, function, *arguments in (
            (
                "The figure of the residual",
                imaging_report.add_residual_histograms,
                images,
                channel,
                self.statistics,
            ),
            *of_mosaic,
            (
                "The figure of the point spread function",
                imaging_report.add_point_spread_function,
                images,
                channel,
                self.given_beam,
            ),
            (
                "The section on the beams",
                imaging_report.add_beams,
                images,
                self.given_beam,
            ),
            (
                "The section on the uv plane",
                imaging_report.add_uv_coverage,
                images,
                channel,
                self.run_input,
            ),
            (
                "The section on the uv grid",
                method_report.add_uv_grid_coverage,
                self.return_dict,
                self.grid,
            ),
            (
                "The section on the statistics",
                imaging_report.add_image_statistics,
                images,
                self.statistics,
            ),
        ):
            guarded(document, title, function, *arguments)

    @_without_large_planes_left
    def add_convergence(self, document):
        """The deconvolution.

        Parameters
        ----------
        document : Report
        """
        convergence_report.add_convergence(
            document, self.return_dict, self.parameters, self.images, self.channel
        )

    @_without_large_planes_left
    def add_method(
        self, document, kernels=None, parameter_defaults=None, kernel_selection=None
    ):
        """How the image was made: the parameters, the kernels and the input.

        Parameters
        ----------
        document : astroviper.distributed_applications.reports.report.Report
        kernels, kernel_selection
            As for :func:`~astroviper.distributed_applications.reports.report.add_kernels_section`;
            ``None`` takes the ``kernels`` of the parameters.
        parameter_defaults : dict, optional
            ``{name: default}`` of the application.
        """
        document.section("How it was run")
        measurement_equation = self.return_dict.get("measurement_equation")
        guarded(
            document,
            "The section on the parameters",
            lambda document: add_parameters_section(
                document,
                self.parameters,
                defaults=parameter_defaults,
                derived=method_report.derived_parameters(
                    self.parameters, self.grid, measurement_equation
                ),
            ),
        )
        if measurement_equation is not None:
            guarded(
                document,
                "The section on the beam models",
                method_report.add_measurement_equation,
                self.images,
                measurement_equation,
            )
        if kernels is None and self.parameters is not None:
            kernels = self.parameters.get("kernels")
        guarded(
            document,
            "The section on the kernels",
            add_kernels_section,
            kernels,
            self.return_dict,
            kernel_selection,
        )
        if self.run_input is not None:
            guarded(
                document,
                "The section on the input",
                add_input,
                self.run_input,
                self.images,
            )
            return
        document.subsection("Input")
        document.note(
            self.problems.get(
                "input", "The input was not given to the report (no parameters)."
            )
        )

    def add_processing(
        self, document, timing_phases, task_name, node_task_timing_phases=None
    ):
        """The processing section
        (:func:`~astroviper.distributed_applications.reports.report.add_processing_section`)
        with the steps of the gridder of the run.

        Parameters
        ----------
        document : astroviper.distributed_applications.reports.report.Report
        timing_phases : list
            Those of the application.
        task_name : str
            What a node task is.
        node_task_timing_phases : list, optional
            Those of its node tasks; the ones of a cube by default.
        """
        guarded(
            document,
            "The section on the processing",
            add_processing_section,
            self.return_dict,
            timing_phases,
            task_name=task_name,
            node_task_timing_phases=method_report.node_task_timing_phases(
                self.grid, node_task_timing_phases
            ),
        )
