# Distributed applications

An application checks its parameters, creates the output store, builds one or
more graphs with GraphVIPER, runs them, and returns a dictionary of results.
The science is in `processing_functions/`; the nodes are in `node_tasks/`.

## Graphs

1. `make_parallel_coord` divides the dimensions, for example `frequency`, into
   chunks.
2. `interpolate_data_coords_onto_parallel_coords` gives the data selection and
   the coordinates of each task.
3. `map` applies the node task to each chunk. `reduce` combines the results:
   `"tree"`, `"tree_n"` or `"single_node"`.
4. `generate_dask_workflow` and `dask.compute` run the graph.

- **The tasks read their data.** Do not make Dask arrays of the input: Dask
  then has a node for each variable, and it cannot see the memory of the image
  that a task holds.
- Send only small objects through the graph. Pass a class by its registry name.
- Do all checks before the first write. A refused call leaves an existing
  output as it was, also with `overwrite=True`. The checks of beam models are in
  `processing_functions/antenna_beams/beam_checks.py`.

[GraphVIPER tutorial](https://graphviper.readthedocs.io/en/latest/graph_building_tutorial.html)

## Threads

There are two levels: the tasks of the graph, and the threads of one task.

- `processing_function_threads` is the largest number of threads with which one
  task computes. It has the same name in each layer, down to the C++ kernels.
- An application resolves `0` (automatic) one time, with
  `utils.data_partitioning.resolve_processing_function_threads`: the CPUs per
  Dask worker thread. The lower layers get the resolved number and do not
  change it.
- An application that calls another application calls it in
  `processing_function_threads_resolved`.
- `tests/unit/distributed_applications/test_processing_function_threads.py`
  runs each application and checks that the number reaches each kernel and FFT.
  Add a new extension module there.

## Parameters

- An application has the decorator
  `@toolviper.utils.parameter.validate(config_dir=...)`. The schema
  `<module name>.param.json` is in the package of the module: in
  `parameter_json/` for the applications of `imaging/`, next to the module for
  the others.
- The schema checks types and permitted strings. Numerical limits and
  conditions between parameters are in Python. For imaging they are in
  `processing_functions/imaging/config_check/`.
- `kernels` and `input_checked` are keyword-only and go to each node task.

## Reports

- `report=None | "html" | "pdf" | "notebook"` makes a report after the output
  is written. `reports.report.make_report` logs a failure of the report; the
  results of the run stay available.
- `reports/` has the common part: `report.py` (the `Report` class and the
  processing section), `pdf_flow.py` (the pages of a PDF), `figure_style.py` (the
  size, texts, colors, units and axes of the figures), `report_plots.py` (images,
  spectra, convergence), `resource_plots.py` (tasks and resources) and `plotting.py`.
  The report of an application is in `<application>_report.py`, for
  `imaging/` in `reports_generation/`.
- The imaging applications share the sections of their reports. They do not know the
  application: they take the images as a dataset with the names and dimensions of a
  cube's image store (`frequency` or `taylor_term`), and the return dict.
  `run_report.py` (`RunReport`) puts the sections in their order. The sections are in
  `summary_report.py` (summary), `imaging_report.py` (images, sources, quality),
  `point_source_report.py` (the point sources beside the pixels of the model),
  `known_sky_report.py`, `convergence_report.py`, `method_report.py`, `input_report.py`,
  `output_report.py` and, for Taylor terms, `taylor_term_report.py`; `run_images.py` reads
  the images. The file of an application opens its files, and adds only what no other
  application has.
- Every number of a report has the noise of the image that it is read from.
  `RunImages.noise_of_residual` is that of the residual, on which the deconvolution
  works; `noise_of_restored`, `noise_of` and `noise_on_the_sky` are for the restored
  image. Both noises differ for a run with a `restoring_beam`: the restoration takes the
  residual to this beam. `restored_noise.py` measures it with the function that restores
  the image; do not write a formula for it. If the deconvolution cleaned noise, the noise
  of the residual is less than that of the restored image: `has_little_noise` finds these
  planes with the noise that the weights give, and the report has a note on them.
- What may be a peak of the noise is told as such. `RunImages.limit_of_noise` gives the
  multiple of the noise that noise alone passes somewhere in the compared pixels with a
  chance of 1 % (`processing_functions/image_analysis/noise_peaks.py`): it depends on the
  number of the pixels and on the beam. Do not write a fixed multiple for this. A largest
  error is the largest one above this limit at its place, or else the largest multiple of
  the noise (`known_sky_report.py::LargestError`).
- A value that is told has its noise (`imaging_report.py::with_noise`,
  `texts_with_noise`). A part of a flux that is below 5 times its noise is a limit.
- A sky model can list point sources beside its pixels (`max_point_sources`). In
  `RunImages.images` the `SKY_MODEL` has them, too, in the nearest pixels and times the
  primary beam. In the image store, in `RunImages.img_xds` and in the statistics of the run
  it has only its pixels. If you need the exact places, take `RunImages.listed_sources`. An
  image shows them with small rings: add `RunImages.rings` to the entries of its panel. The
  report of a run without a list has nothing on it.
- `taylor_images.py` gives the images of a continuum run the names of a cube's images,
  and calculates the noise of the Taylor terms and of the spectral index. A known sky is
  compared with the terms that the deconvolution fits, with the same weights and primary
  beams (`processing_functions/image_analysis/taylor_terms.py`). If you change the fit in
  the imager, change it there too.
- A mosaic has sections of its own (`mosaic_report.py`): its phase centres with the
  epochs and the integrations, and the noise at each place. `RunReport` finds the phase
  centres in the image if the application records `return_dict["phase_centers"]`; the
  text of the module tells its entries. Thus each application that images a mosaic has
  these sections.
- A run records what only its report needs (the weights and the noise of the channels,
  the samples beyond the uv grid) if it has `report`. Without `report` it keeps its
  results and its time. A report made later leaves out what was not recorded.
- In the report of an imaging application the results come first and the technique
  last. Leave out what a run did not record, with a note.
- The page shows what every reader needs. Raw records, data sets, parameters at their
  defaults and tables of times go into folds (`Report.fold`); a PDF names the folds that
  it leaves out. Outside of the folds a text has no names of variables or of keys of a
  dict; only a note that tells how to get what is missing names a parameter.
  `Report.problem` is for what makes a result doubtful, before the results.
- The numbers of a column of a table have one unit, in the name of the column
  (`figure_style.py::columns_in_one_unit`).
- The summary tells for each effect of the instrument if the run corrected it, and how
  (`method_report.py::correction_rows`). An effect that was not corrected has its row,
  too, so that two runs can be compared.
- The comparison of an image with the sky that was simulated is a section too
  (`add_known_sky_comparison`): `make_report(return_dict, known_sky_image=...)`
  adds it to the report of a finished run. Its numbers come from
  `processing_functions/image_analysis/known_sky_comparison.py`. Do not write such
  a comparison in a script.
- `compare_runs`, beside `make_report` of `image_cube_single_field`, compares several runs
  of the same data, for example with and without a correction, with the sky that was
  simulated or with the first run (`compare_runs_report.py`). Its tables tell what is
  different between the runs with the texts of the summary (`RunReport.rows`), so that a
  new row of the summary is also in the comparison. If the summary leaves out a row for
  another reason than that the value is not known, give this reason a text in
  `compare_runs_report.py::_LEFT_OUT`. All runs are compared in the same places: the
  channels with data and the pixels with a value that each of them has. Runs that read the
  same data and have the same restoring beam get one noise. The report keeps only texts,
  numbers and images as small as they are drawn (`report_plots.py::small_plane`) of a run
  before it reads the next one.
- An image can be larger than the memory. A section takes the planes of one channel
  through `RunImages` (`planes`, `image_of`), which reads the other channels of the same
  chunk of the file with it and keeps them for the next section. What needs all channels
  takes one of the `blocks_of_channels` after the other, so that each chunk is read once.
  Take one Stokes plane after the other (`planes(name, channel, label)`) where you do not
  need them together: only that plane of a large image is read then. `RunReport` releases
  the large planes at the end of each section.
  Do not copy a plane to change its unit, to leave out pixels or to take the difference of
  two: a figure takes a `figure_style.py::CalculatedPlane`, which is calculated some rows at
  a time. Do not calculate an image in the threads of dask: each of them keeps the memory
  that it needed. `compare_runs_report.py::_CorrectedWhenRead` calculates one plane after
  the other in the thread that reads it.
- A figure of a report is also a picture for a memo. A reader who sees only this
  picture must understand it. Thus:
  - Make it with `page_figure` and `finish_figure`. It is 7 inches wide, with
    texts of 8 points. The title tells what the figure shows. The line below the
    figure tells the meaning of lines, contours and marks.
  - Write the quantity and its unit at each axis and color bar, in words, not as
    names of variables.
  - Make a new figure function in `report_plots.py` or `resource_plots.py`, not in
    a script or notebook.
  - Lines must differ in marker or dash, not only in color. Use the colors of
    `figure_style.py`.
- `Report.figure(figure, name)` also writes the figure to
  `<report>_files/figures/` as `<number>_<name>.png`. The report shows this PNG
  file. With `figure_formats=("png", "pdf")`, which each function that makes a
  report has, there is also a PDF file. It costs as much time as the PNG file.
- `tests/unit/distributed_applications/conftest.py` examines each figure of each
  report that a test makes (`tests/utils/figures.py`). The test fails if a text is
  cut, if two texts overlap, or if an axis has fewer than three numbers. Look at a
  new figure as a picture too: for a small, a large and an unusual case.
- `return_dict["report_arguments"]` holds what `make_report` of the module needs
  to make the report later.
- Record `return_dict["compute_resources"]`
  (`utils.data_partitioning.get_compute_resources`) before the first graph runs.
  The plots of the resources use it.

## Imaging

- `imaging/driver_steps.py` has the steps that the imaging applications share.
- `run_cube_imaging(imager, ...)` is the body of a cube application. The public
  function has the decorators, the signature with its defaults and the docstring,
  and hands over all its arguments. `"image_" + imager` is the name of the
  application, of its node task, of its processing function and of its block in a
  parameters file. The bodies write these names out where they choose between them:
  `tests/unit/kernels/test_kernels_threading.py` follows the names.
- `run_continuum_imaging(imager, ...)` is the body of a continuum application in the same way.
  The public function chooses the registry name of the imager from its parameters.
- With `beam_models`, `run_continuum_imaging` gives the opened data to
  `imaging/continuum_wide_field_cycles.py`. The setup is a graph of its own, and so are the
  PSFs of the regions, each residual update with its model update, and the end. The image
  channels are groups of the channels of the data (`make_frequency_groups`), and a map task
  has one or more of them. Between two graphs no image is in the memory: the nodes keep what
  the next ones need in caches of the image store, which are removed at the end, also after
  an error. The outcome `"repeat"` of a model update asks for a residual update that is not
  counted as a cycle.
- `imaging/continuum_task_memory.py` divides the work of these graphs: the numbers of tasks,
  of data blocks and of planes that are cleaned at once. `continuum_stage_bytes` has what a
  task of each stage holds at its peak, from the sizes of its arrays; the bytes for a
  visibility are measured. `stage_memory` in the returned dictionary has these estimates
  beside the measured peaks. Compare them after a change of a stage. Each map task gets a
  copy of all its parameters, so give it only what it reads.
- `image_cube_single_field` also takes a Measurement Set v2. XRADIO's
  `xradio_msv2` engine reads it. Run such an input with processes, not threads:
  python-casacore holds the GIL.
- With `beam_models`, a cube application compares the stored data with the
  image and the models before the first write (`preflight_wide_field_inputs` of
  the node tasks). The result is the attribute `measurement_equation` of the
  image and a key of the returned dictionary. The image has the frame of the phase
  centre of the data. The tasks open the models by their paths; the report keeps
  only the name of a model that is given as a dataset. `data_effects` is `None` by
  default, which is right only for data that are simulated without them, and nothing
  tells the application where the data come from. The text of the parameter says which
  effects measured data need.
- `image_cube_mosaic` images all that the processing set holds in one image. It does
  not choose fields or epochs: a user selects them before. An error tells the user to
  give `pointing="phase_center"` if the data have no pointing table; it is never
  assumed. `return_dict["phase_centers"]` tells where and when each Measurement Set
  observed the image, and how many of its integrations each image channel uses.
- A task of a mosaic loads only the integrations whose beams reach the image in one of its
  channels. `driver_steps.py::select_integrations` puts them into the `data_selection` of
  the task, as at most 64 slices: only small objects go through the graph. The loaders
  take them for Measurement Sets v2 and v4. What a task calculates from all integrations of
  a Measurement Set must come from the application, as the step of the pointing table and
  the end of the beams do. Otherwise the images depend on this selection.
- `image_continuum_mosaic` does the same for a continuum image. It hands over to
  `run_continuum_imaging`, and has only the parameters of one field that have a choice with
  `beam_models`; `_NOT_FOR_A_MOSAIC` has the values of the others. Give a new parameter of
  `image_continuum_single_field` to one of the two.
- `calculate_mapping_parallelism_for_cube_imaging` chooses the number of tasks from
  the memory of one task. `imaging/task_memory.py` has what a task needs beside its
  images: the model update and, with `beam_models`, the visibilities, the gridder, the
  tables of the beams, the PSFs of the regions of a mosaic and the sky models that the
  cycles keep. Functions beside the code tell the memory of the model update, of the
  gridder and of the degridder. The numbers of the visibilities are measured: measure
  again after a change of a stage. The others follow from the sizes of the arrays.
  The tasks that a worker has at a time share its memory (`share_memory_of_workers`): a
  cube with one channel can use all that one worker has.
- `imaging/find_continuum/findContinuum.py` is a copy of ALMA pipeline code. Keep
  it near its source; Ruff does not format it.
