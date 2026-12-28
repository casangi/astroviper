# AGENTS.md: AstroVIPER

This file is for people and AI agents who develop AstroVIPER. It holds the
rules that apply to all the code. The rules of one part of the code are in an
`AGENTS.md` file next to that code.

## 1. Read the file of the code that you change

Before you change code in one of these folders, read its `AGENTS.md`, and the
`AGENTS.md` of each folder above it.

| When you work on | Read |
| --- | --- |
| Dask graphs, threads per task, parameter schemas, reports | [`distributed_applications/AGENTS.md`](src/astroviper/distributed_applications/AGENTS.md) |
| Graph nodes, reads and writes of chunks, caches | [`node_tasks/AGENTS.md`](src/astroviper/node_tasks/AGENTS.md) |
| Science functions, C++ kernels, FFTs, beams, coordinates | [`processing_functions/AGENTS.md`](src/astroviper/processing_functions/AGENTS.md) |
| Imagers, gridders, weights, primary beams, configuration checks | [`processing_functions/imaging/AGENTS.md`](src/astroviper/processing_functions/imaging/AGENTS.md) |
| Hogbom, Asp, MT-MFS or a new deconvolver | [`deconvolvers/AGENTS.md`](src/astroviper/processing_functions/imaging/model_update/deconvolvers/AGENTS.md) |
| The simulator | [`processing_functions/simulation/AGENTS.md`](src/astroviper/processing_functions/simulation/AGENTS.md) |
| Fast CPU and GPU kernels, the `kernels` parameter | [`_kernels/AGENTS.md`](src/astroviper/_kernels/AGENTS.md) |
| Data groups, I/O helpers, shared parameter descriptions | [`utils/AGENTS.md`](src/astroviper/utils/AGENTS.md) |
| Notebooks | [`docs/AGENTS.md`](docs/AGENTS.md) |
| Tests | [`tests/AGENTS.md`](tests/AGENTS.md) |

[WORKED_EXAMPLE.md](WORKED_EXAMPLE.md) follows one cube image through all the
layers. [IMAGE_QUALITY_METRICS.md](IMAGE_QUALITY_METRICS.md) defines the image
quality metrics of `image_analysis`; change it when you change a metric.

Keep these files short. Write what is true now and why, not what changed. Put a
rule in the file nearest to the code that it applies to, and in one file only.
A new `AGENTS.md` needs a row in the table
(`tests/unit/test_agents_files.py` checks this).

## 2. The packages

AstroVIPER reduces radio-astronomy data in parallel. It is one of the VIPER
packages:

| Package | Contents |
| --- | --- |
| [ToolVIPER](https://github.com/casangi/toolviper) | Log, parameter validation, Dask clusters, test data |
| [XRADIO](https://github.com/casangi/xradio) | Data model and I/O: processing sets (Measurement Set v4), images, calibration data |
| [GraphVIPER](https://github.com/casangi/graphviper) | Map and reduce graphs, on Dask or MPI |
| **AstroVIPER** | The science: flagging, calibration, imaging, image analysis, simulation |
| [FlowVIPER](https://github.com/casangi/flowviper) | Workflows of AstroVIPER's distributed applications |

The language is Python (versions: `requires-python` in
[pyproject.toml](pyproject.toml)), with compute kernels in C++23. All data are
`xarray` objects.

## 3. Install, build and test

[README.md](README.md) has the installation.

```bash
pip install -e '.[all]'      # build the C++ and install; repeat after a C++ change
pytest tests/unit            # unit tests
pytest tests/component       # science validation, slow, downloads data
pre-commit run --all-files   # ruff, nbstripout, shared parameter descriptions
```

- Ruff formats and checks the code. Do not format by hand.
- Add or change the tests of all code that you change.

## 4. Four layers

```
src/astroviper/
├── distributed_applications/  build and run the graphs; create the output stores
├── node_tasks/                the functions of the graph nodes; read and write chunks
├── processing_functions/      the science, on data in memory; the C++ kernels
└── utils/                     helpers without science
```

- A layer calls itself or a lower layer, never a higher one
  (`tests/unit/test_layer_rule.py` checks every import).
- Science is only in `processing_functions/`. Graph code is only in
  `distributed_applications/`. Input and output data are read and written only
  in the upper two layers, through `utils/io/`.
- Each layer has the same subpackages for the parts of the science: `imaging`,
  `image_analysis`, `simulation`, `visibility_manipulation` and so on. A
  function has the same place in each layer.
- `calibration/`, `data/` and `_kernels/` are outside the layers.

## 5. Data model

The [XRADIO documentation](https://xradio.readthedocs.io/en/latest/) defines
the data.

- **Processing set** (`ps_xdt`): an `xarray.DataTree` of Measurement Sets.
- **Measurement Set v4** (`ms_xdt`, `ms_xds`): `VISIBILITY`, `WEIGHT`, `FLAG`
  over `(time, baseline_id, frequency, polarization)`, and `UVW`.
- **Image** (`img_xds`): sky variables over
  `(time, frequency, polarization, l, m)`, grids over
  `(time, frequency, polarization, u, v)`. Continuum sky coefficients use
  `taylor_term` internally and `frequency_polynomial` on disk. Continuum PSF
  moments use `psf_taylor_order` internally and `frequency_polynomial_moment`
  on disk.
- **Angles are in radians** in all data and in node tasks, processing functions
  and utilities. A distributed application converts the angles that a user
  gives in other units before it calls the lower layers. Code for a file format
  with other units, for example FITS, converts at the read or the write
  (`tests/unit/test_angle_units.py` checks the source).
- `open_*` functions are lazy, `load_*` functions read the data into memory.
- **Data group**: a dictionary in `attrs["data_groups"]` that gives the
  variable of each role, for example
  `{"correlated_data": "VISIBILITY_CORRECTED", "flag": "FLAG"}`. One dataset
  can thus hold more than one version of a variable. Read and register data
  groups only with `utils/data_group_tools.py` (see
  [`utils/AGENTS.md`](src/astroviper/utils/AGENTS.md)).
- Prefer the XRADIO accessors (`.xr_ps`, `.xr_ms`, `.xr_img`) to your own code.

## 6. Performance

Visibilities, grids and images are large. Memory and speed are part of the
design of each function.

- **Do not copy a large array if there is an alternative.** Work in place, on
  views, or in blocks of rows. If a copy is necessary, a comment gives the
  reason.
- Use NumPy operations on whole arrays. Where these are not sufficient, write a
  C++ kernel. The kernel works on the memory of the NumPy arrays.
- Measure a performance change. Give the time and the peak memory before and
  after it.
- Stages record their time under `T_*` keys. Add one for a new stage.

## 7. Code

### Names

- Coordinates are in lower case (`frequency`, `l`). Data variables are in upper
  case (`SKY_RESIDUAL`). A new version of a variable is its name, `_` and a
  descriptor (`VISIBILITY_MODEL`).
- Functions and variables are in `snake_case` and descriptive (`image_size`,
  not `imsize`). Classes are in `CamelCase`.
- A quantity has one name in all layers. A value has one spelling. There are no
  aliases. A value or combination that is not supported raises an error; the
  code does not replace it by another one.
- **An imaging cycle** is one **residual update** and then one **model
  update**. Do not write "major cycle" or "minor cycle". A CASA parameter name
  can be given in brackets: `max_cycles` [CASA `nmajor`].

### Functions

- **One name per object.** A function changes an argument in place and does not
  return it, or it returns a new object and does not change the argument. The
  docstring of an argument that is changed says "Changed in place". Only
  decorators and functions with an output buffer (`out=`, `overwrite_x=`) are
  different.
- Raise `ValueError`, `TypeError` or `KeyError` for bad input, with the name and
  the value. Do not use `assert` for this.
- Before you write a function, look for one in AstroVIPER, XRADIO, ToolVIPER
  and GraphVIPER.

### Interface classes

A class is used only where more than one implementation has the same interface:
the imagers, the gridders and the deconvolvers.

- The metaclass `utils.interface.Interface` permits only static methods and
  constants. There are no instances and there is no state.
- A constant declares what an implementation supports. Other code reads the
  constant and does not test the name.
- A registry (`make_registry`) gives the class of a name. It refuses a class
  that does not implement each method. Functions pass the name, a string, not
  the class.

### Style

- Import with absolute paths. Relative imports are only in `__init__.py`.
- Import heavy or optional packages (dask, zarr, matplotlib, C++ extensions) in
  the function that uses them, as the functions near it do.
- Write NumPy docstrings for public functions. A parameter that more than one
  public function has gets its description from a registry
  ([`utils/AGENTS.md`](src/astroviper/utils/AGENTS.md)).
- Comments and docstrings say what the code does and why. They do not tell the
  history of the code.
- Use `toolviper.utils.logger`, not `print`. In node tasks and processing
  functions, information is at the `debug` level.

## 8. A change is complete when

- the tests pass and cover the new code (80% or more for a new feature);
- `pre-commit run --all-files` passes;
- public functions have docstrings, and a new feature has a notebook;
- time and memory are measured for code that processes large arrays, on data of
  a real size, and compared with CASA for a new algorithm.
