# Processing functions

The science. A processing function works on `xarray` and NumPy objects in
memory. It does not read or write the input or output data, and it does not
know the graph. `imaging/` and `simulation/` have their own `AGENTS.md`.

## All dimensions

A processing function accepts the full dimensions of the data that it works on:
`(time, frequency, polarization, l, m)` for an image,
`(time, baseline_id, frequency, polarization)` for a Measurement Set. It never
assumes one channel, time or polarization. A loop over a dimension is in the
node task.

## Shared modules

Use these. Do not write a second version.

| Module | Contents |
| --- | --- |
| `fft.py` | All FFTs in Python: transforms, shifts, frequencies, `next_fast_len` |
| `antenna_beams/` | Beam models, voltage and power beams, Jones and Mueller matrices, the round beam of an array, aperture fits, checks of the models against the data |
| `coordinates/` | Projections, rotations, axis lookups, frame conversions, parallactic angles, positions of observatories, geometry of an observation, velocity of the antennas, the directions that they see, and the scale of the baselines that follows from it |
| `visibility_prediction/` | Exact visibilities of point sources and pixels through the beams of the antennas (`make_antenna_response`, `mean_antenna_response`, `add_point_source_visibilities`, `image_point_sources`, `taylor_point_sources`), also with the effects of measured data (`data_effects.py`), and the list of the point sources of a sky model between its pixels (`point_source_list.py`) |
| `image_analysis/gaussian_math.py` | Values of a Gaussian, conversions of its parameters |
| `image_analysis/image_values_at.py` | Values of images between the centres of their pixels |
| `include/` | C++ headers that all kernels use |

- **FFT.** `fft_backend` is `"numpy"`, `"scipy"` or `"pyfftw"`. The
  applications, node tasks and processing functions use `"scipy"` by default.
  The functions of `fft.py` have no default: pass the backend of the run. The
  arguments are those of `scipy.fft`, with `processing_function_threads` for
  the number of threads. A transform with `overwrite_x=True` works in the
  memory of its input: use the array that it returns. `fft2` and `ifft2` take
  `lines` if only some lines have values, or are needed. No other module imports
  an FFT library (`tests/unit/test_fft_module_rule.py`). numpy runs one thread.
  The last bits of a scipy transform depend on the number of threads.
- **Beams.** Start from a beam model of `antenna_beams/beam_models.py`. Add the
  diameters of a new telescope to its `AIRY_DISK_DIAMETERS`, and nowhere else.
  `symmetric_beam_image` evaluates an Airy disk or a beam polynomial on an
  image; `symmetric_beam_response` at given angles. The imagers and the
  simulator call the same functions.
- **Geometry of an observation.** `add_observation_geometry` calculates it once
  and keeps it, with the beam model of each antenna, in the sub-dataset
  `observation_geometry_xds` of the Measurement Set. The pointing table goes out
  of the memory. The sub-dataset stays right when channels or baselines are
  selected; `baseline_antennas` gives the antennas of the baselines that are
  left. Select times with `ps_xdt[name] = ps_xdt[name].isel(time=...)`: it cuts
  the sub-dataset, too. `drop_times_outside_image` does this for a mosaic: it
  leaves out the times whose beams do not reach the image in any channel.
  `join_measurement_sets` makes one Measurement Set of those that differ only in
  their times, and joins their sub-datasets as well.
- **Effects of measured data.** The parameter `data_effects` names those that the
  predicted visibilities have: `"aberration"` (the array moves with the Earth and sees
  the distances on the sky up to 1e-4 shorter or longer), `"channel_width"` and
  `"integration_time"` (a visibility is the mean over both), `"hanning_smoothing"` in the
  place of `"channel_width"` (it has a quarter of each neighbouring channel) and
  `"beam_motion"` (the antennas move over the sky within an integration). The text of the
  parameter says which of them measured data need.
  `add_data_effects` (`visibility_prediction/data_effects.py`) puts what the kernels need into
  `observation_geometry_xds`: a variable there marks data that have the effect. Call it
  once, after `add_observation_geometry` and before any time is left out or any function
  reads `uvw`. For `"aberration"` it gives the baselines in the memory the scale of the
  apparent sky (`scale_uvw_by_aberration`), with one factor for each integration:
  weights, gridders and tables then need nothing else. The factor depends on the observer
  of the frequencies, because converted ones have a part of the effect already.
  `check_data_effects` is for the check before a run: it refuses data without the metadata
  that an effect needs, and leaves the baselines as they are.
  `make_antenna_response` takes `measurement_effects(geometry)`, and the prediction has the
  effects. It makes the apparent directions of the sources and the beams itself, and takes
  the scale out of the baselines again: give it the scaled ones, not those of the data.

## C++ kernels

Python owns the memory of all large arrays. A kernel gets pointers to it, reads
in place and writes in place.

1. **No conversion.** Each array argument of a binding has `.noconvert()`.
   Never use `forcecast`. An array that the kernel writes is an untyped
   `py::array`, and the binding checks its dtype: a typed argument lets
   pybind11 make a copy, and the result is then lost. Only a vector of a few
   elements can be converted.
2. **Check first.** Check the dtype, the shape, C-contiguity
   (`array_contiguity.hpp`) and, for an output, that it is writeable. Use the
   helpers of `array_dtype.hpp`; `checked_buffer` (`checked_buffer.hpp`) checks
   all of these but the shape. Raise a clear error.
3. **Visibility samples** (data, weights) come in single or double precision,
   with any strides, for example one channel of a chunk. Read them through
   `SampleView` (`sample_view.hpp`). The caller makes no copy.
4. **Alignment.** Dask can give a buffer that is not aligned. Use
   `scalar_load` and `scalar_store` (`scalar_buffer.hpp`) for it, not a copy.
5. **Results** go into arrays of the caller: grids and normalizations are added
   to, model and residual are changed.
6. **Release the GIL** (`py::gil_scoped_release`) around the computation, after
   you have the pointers.
7. **Threads.** `processing_function_threads` is the total for the kernel. Use
   `parallel_for.hpp`, or `thread_pool.hpp` for loops that are too short for new
   threads; do not call `std::thread::hardware_concurrency()`. A number below 1
   gives one thread. FFTs in a parallel loop share the number.
   The result must not depend on the number of threads. The one exception is
   the anti-alias gridder, whose threads add into shared cells.
8. **FFTs in C++** use `include/fft.hpp` (pocketfft). The passes by rows and by
   columns of `include/fft_passes.hpp` do not need an image beside the spectrum:
   they get each row when they transform it, and give each row when it is ready.
9. **Work arrays** as large as an image are a `Buf` (`include/work_buffer.hpp`),
   which gives the memory back to the system. Free each one when it is not
   needed any more, and make none that a pass over rows can replace.

Build:

- [`cmake/AstroviperPybind.cmake`](../../../cmake/AstroviperPybind.cmake) has
  the compiler settings of all kernels. Change a setting there and in no other
  file. Keep `-ffp-contract=off`: it makes the results the same on different
  computers.
- The build type is in `pyproject.toml` (`[tool.scikit-build.cmake]`).
- A new kernel is a folder with `include/`, `src/`, `python/bindings.cpp` and a
  `CMakeLists.txt` that calls `astroviper_add_pybind_module`.

## Alternative kernels

A function on the way to a kernel takes the keyword-only argument `kernels`
(default `None`) and passes it on. Only the function that calls the kernel
resolves it:

```python
if kernels is not None:
    from astroviper._kernels import resolve

    anti_alias_grid = resolve(kernels, "grid", "anti_alias_grid")
```

`tests/unit/kernels/test_kernels_threading.py` checks the path of each kernel.
