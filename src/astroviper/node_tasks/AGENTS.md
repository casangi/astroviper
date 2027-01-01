# Node tasks

A node task is the function of one graph node. It reads its chunk, calls
processing functions, writes its part of the output and returns a dictionary.
The distributed application creates the stores.

## Input and output

- `load_data.py` reads processing sets and images. `imaging/task_input.py` makes
  the empty image of an imaging task and loads its visibilities. Use them in a
  new imaging task. A task that needs the antennas, phase centres and pointings
  loads the processing set with `load_sub_datasets=True` and calls
  `add_observation_geometry` once, before it selects channels. With `beam_models`
  the cube task also opens the models and subtracts the known sources at this place
  (`_prepare_wide_field`). Right after `add_observation_geometry` the data get what the
  prediction needs for `data_effects` (`add_data_effects`), with the length of each
  integration from `load_integration_times=True`. In the task of a mosaic the
  integrations whose beams do not reach the image are left out after that, and those that a
  channel does not use before the channel is imaged. Then the known sources are
  subtracted, and the Measurement Sets that differ only in
  their times are joined. `load_sub_datasets=True` also brings the stored attributes of
  `time` and `frequency`. The continuum task loads one image channel after the other. It keeps
  the sub-datasets and the geometry for the next ones with the same integrations.
- `io_engine="chunk"` reads and writes Zarr chunks and FITS blocks directly
  (`utils/io/chunk_io/`). `"xradio"` uses XRADIO and zarr-python. The two give
  the same output.
- A task writes only complete chunks (or shards) of the output, so that two
  tasks never write the same file.
- A loop over a dimension is here, not in a processing function. The cube task
  images one frequency channel at a time, and each channel has its own imaging
  cycles. Its body is `run_cube_imaging_task(imager, ...)`; the public function has
  the signature with its defaults and hands over all its arguments.
- Release a large object as soon as it is not necessary. `utils/data_tree.py`
  helps with trees that hold references to themselves: that is each Measurement
  Set with sub-datasets, also one that `isel` made. `tree[name] = other_tree` and
  `DataTree.from_dict` put a copy into the tree, and `other_tree` stays:
  `move_into_tree` takes it apart.
- Keep the `repr` of an exception, not the exception: it holds the variables of all
  functions that it went through.

## Return value

- `timing_node_tasks` is a DataFrame with one row: the `T_*` columns, the task
  number, and the identity of the process and thread. `utils/task_records.py`
  has the functions for this (`with_resource_usage`, `gather_timing`,
  `reduce_record`). The reports read these columns.
- A cube task that cannot read or write its chunk records the failure and
  returns. The other tasks continue. An error of the settings or of the beam
  models stops the run.

## Caches of the continuum imager

The residual updates after the first use again the imaging weights, the
gridded observed visibilities and the primary beams of the first one. Three
parameters tell where they are: `weight_memory_mode`, `visibility_memory_mode`
and `wideband_primary_beam_memory_mode`.

| Mode | Place |
| --- | --- |
| `"in_place"` | A group of the output store, which the application removes at the end |
| `"in_memory"` | The driver, which sends each task its part |
| `"recompute"` | None; each cycle calculates them again (not for the weights) |

`utils/io/continuum_cache.py` has the names of the caches and the policy. The
constant `caches` of an imager tells which ones it uses.

The imager with `beam_models` does not have these parameters. Its nodes
(`imaging/image_continuum_wide_field.py`) keep all of it in the image store:

| Cache | Written by | Read by |
| --- | --- | --- |
| `imaging_weights` | Setup, but not natural weights, which each task makes again | Residual update |
| `gridder_tables` | Setup, for a gridder with a beam: one set for each image channel, so that all blocks and tasks use the same tables and the same uv grid | Residual update; for a mosaic also PSFs of the regions, which need the round beams |
| `region_weights` | Setup | PSFs of the regions |
| `region_functions` | PSFs of the regions | Model update |
| `clean_mask` | The application (the mask of the user), model update (the automatic one) | Model update |
| `residual` | Model update | Next model update, the last node |
| `sky_model` | Model update, if a sky model has more than 50 MB. A smaller one goes through the graph | Residual update, next model update, the last node |

The entries of the last three have the number of their residual update in their names. So a
model update that failed can run again: it still finds what the last one has left. The
application removes them when the next graph has ended.
