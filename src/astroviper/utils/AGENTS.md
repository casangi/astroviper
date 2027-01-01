# Utilities

Helpers without science. A function that knows astronomy, geometry or imaging is
in `processing_functions/`. A function that makes a figure is in
`distributed_applications/reports/`.

| Module | Contents |
| --- | --- |
| `data_group_tools.py` | Read, make and register data groups |
| `data_partitioning.py` | Number of chunks, CPUs and memory of the workers |
| `data_tree.py` | Release of `xarray.DataTree` objects, and their move into another one |
| `interface.py` | `Interface` and `make_registry` |
| `index_slices.py` | Places of an axis as a short list of slices, for the selection of a task |
| `pairwise_sum.py` | The sum of an array in pieces, with the bits of `numpy.sum` |
| `param_docs.py` | Descriptions of parameters that functions share |
| `polarization_labels.py` | Names and order of correlations |
| `task_records.py` | Timing, identity and memory of a graph node |
| `timing.py` | Tables of times |
| `value_checks.py` | Checks of numbers and of shapes |
| `io/image_store.py` | Variables, chunks and data groups of the image store |
| `io/chunk_io/` | Direct reads and writes of Zarr chunks and FITS blocks |
| `io/continuum_cache.py` | Caches of the continuum imager |
| `io/antenna_response_model.py` | Aperture models of antennas (`.arm.zarr`) |
| `io/measurement_set_v*.py` | Measurement Sets v2 and v4 |

## Data groups

Always use these functions. Do not write into `attrs["data_groups"]`.

```python
from astroviper.utils.data_group_tools import (
    create_data_groups_in_and_out,
    modify_data_groups_xds,
)

data_group_in, data_group_out = create_data_groups_in_and_out(
    img_xds,
    data_group_in_name="residual",
    data_group_out_name="model",
    data_group_out_modified={"sky": "SKY_MODEL"},
    overwrite=False,
)
# ... compute the variable data_group_out["sky"] ...
modify_data_groups_xds(
    img_xds,
    data_group_out_name="model",
    data_group_out=data_group_out,
    description="Deconvolved model image.",
)
```

- The output group has the roles of the input group. `data_group_out_modified`
  gives the roles that have another variable.
- With `overwrite=False`, an output variable that exists raises an error.
- `set_data_group_roles_xds` changes roles of a group that exists.
- For a full processing set use `create_ps_xdt_data_groups_in_and_out` and
  `modify_data_groups_ps_xdt`. All its Measurement Sets must have the same
  groups.
- Roles are in lower case (`correlated_data`, `weight_imaging`, `sky`,
  `point_spread_function`), variables in upper case. A new role must also be in
  the schema of XRADIO.

## Shared descriptions of parameters

A parameter that more than one public function has gets its description from a
registry, not from a copy.

1. Write the description in `processing_functions/<part>/_param_docs.py`.
2. Put `@shares_param_docs` on each function that has the parameter, and its
   file in `_target_files()` of `param_docs.py`.
3. Run `python -m astroviper.utils.param_docs sync`. `check` runs in pre-commit
   and in CI.

Do not edit such a description in a docstring: `sync` replaces it. The line
`name : type, default` stays in the docstring of each function.

The applications and the node task of a mosaic have the parameters of those of one
field. `_TEXTS_FROM` tells `sync` to copy a description that is in no registry from
there. So write it in the docstring of one field, or, if a mosaic needs its own words,
in the registry under `"image_cube_mosaic.<parameter>"` or
`"image_continuum_mosaic.<parameter>"`.
