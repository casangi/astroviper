# AstroVIPER

AstroVIPER (Visibility and Image Parallel Execution Reduction) is in development.

[![Python 3.12 3.13 3.14](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue)](https://www.python.org/downloads/release/python-3140/)
[![Linux Tests](https://github.com/casangi/astroviper/actions/workflows/python-testing-linux.yml/badge.svg?branch=main)](https://github.com/casangi/astroviper/actions/workflows/python-testing-linux.yml?query=branch%3Amain)
[![macOS Tests](https://github.com/casangi/astroviper/actions/workflows/python-testing-macos.yml/badge.svg?branch=main)](https://github.com/casangi/astroviper/actions/workflows/python-testing-macos.yml?query=branch%3Amain)
[![ipynb Tests](https://github.com/casangi/astroviper/actions/workflows/run-ipynb.yml/badge.svg?branch=main)](https://github.com/casangi/astroviper/actions/workflows/run-ipynb.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/casangi/astroviper/branch/main/graph/badge.svg)](https://codecov.io/gh/casangi/astroviper/branch/main/astroviper)
<!-- [![Documentation Status](https://readthedocs.org/projects/astroviper/badge/?version=latest)](https://astroviper.readthedocs.io) -->
[![Version Status](https://img.shields.io/pypi/v/astroviper.svg)](https://pypi.python.org/pypi/astroviper/)

## Installation

Create a virtual environment using any tool of your choice (`venv`, `uv`, `mamba`, `conda` etc.)
and run

```
pip install astroviper
```

To convert Measurement Set v2 (MSv2) data or image it directly, also install the
casacore table backend, [arcae](https://github.com/ska-sa/arcae), which XRADIO uses
and which has wheels for Linux and macOS:

```
pip install "astroviper[casacore]"
```

### Platforms and kernels

| Platform | reference kernels | fast CPU kernels | GPU kernels |
|---|---|---|---|
| Linux x86_64 | yes | yes | with the `gpu` extra and an NVIDIA GPU |
| Linux aarch64 (e.g. NVIDIA Grace) | yes | yes | with the `gpu` extra and an NVIDIA GPU |
| macOS arm64 | yes | yes | no (no CUDA) |

Wheels are published for CPython 3.12-3.14 on these platforms. Elsewhere pip builds the package from the
sdist, which needs a C++23 compiler: GCC >= 14, Clang >= 19 or Apple Clang >= 17 (Xcode 16.3). NVHPC (`nvc++`) is
not supported for the C++ build. Install the GPU kernels' dependencies only where a GPU is used:

```
pip install "astroviper[gpu]"                  # CuPy and its CUDA libraries (Linux x86_64 and aarch64)
python -m astroviper._kernels --report         # what this installation's kernels and this host offer
python -m astroviper._kernels --check gpu      # checks a selection before a long run
```

pip cannot show anything when it installs a wheel, so `--report` is how to see whether the fast and GPU kernels
are available on a machine: it lists each kernel module (built, or skipped with the reason), CuPy, NVRTC, cuFFT
and the NVIDIA driver, touching no device. A `kernels` selection that needs something missing fails at its start
with the reason.

### Developer Setup

```bash
git clone git@github.com:casangi/astroviper.git
cd astroviper
pip install -e '.[all]'     # builds the C++ extensions; '[all]' adds test/docs/interactive deps
                            # (on Ubuntu 24.04, whose default GCC is 13: CXX=g++-14 pip install -e '.[all]')
pre-commit install          # installs ruff + nbstripout git hooks
```
- **After editing any `.cpp` / `.hpp` / `CMakeLists.txt`** you must rebuild for
  the change to take effect (the C++ is compiled at install time):
  ```bash
  pip install -e '.[all]'   # or: pip install .
  ```
  `scikit-build-core` caches in `build/{wheel_tag}/`; if a build behaves oddly,
  delete `build/` and reinstall. The -e creates an editable Python installation.

## Imaging applications

| Application | For | Result |
|---|---|---|
| `image_cube_single_field` | one phase centre | a cube; with `beam_models`, in full polarization with the beam, the pointing and the parallactic angle of each antenna |
| `image_cube_mosaic` | many phase centres in one image, also an observation that scans | a cube with the beams of the antennas (`beam_models`) and the same noise everywhere |
| `image_continuum_single_field` | one phase centre | one image of all channels, also with Taylor terms; with `beam_models`, in full polarization with the beams of the antennas in each channel |
| `image_continuum_mosaic` | many phase centres in one image, also an observation that scans | the Taylor terms of all channels with the beams of the antennas (`beam_models`), one primary beam for the whole band and the same noise everywhere |

All four are in `astroviper.distributed_applications.imaging`. An application images all fields and epochs that its
processing set holds. To image a part of them, select it before.

`image_cube_mosaic` and `image_continuum_mosaic` clean one image of all pointings. They share one uv grid, and the
visibilities of the model are predicted for each antenna with its own beam and pointing. The images `SKY_RESIDUAL`, `SKY_MODEL` and
`SKY_RESTORED` are the sky times `PRIMARY_BEAM`, so that their noise is flat. `SKY_RESTORED_PRIMARY_BEAM_CORRECTED`
is the sky, and its noise goes as 1 / `PRIMARY_BEAM`. The point sources that the imager finds are not in `SKY_MODEL`.
`POINT_SOURCE_FLUX` and `POINT_SOURCE_RA_DEC` list them, with the flux densities of the sky itself and their exact
places. With `beam_models`, `image_cube_single_field` makes the same images and the same list. The restored Taylor terms of a continuum image are
`SKY_RESTORED_FLAT_NOISE` and `SKY_RESTORED_FLAT_SKY`. See
[the tutorial on a cube](docs/distributed_applications_tutorials/imaging/mosaic_cube.ipynb).

## Fast CPU and GPU kernels

The imaging, point spread function, feather and simulation drivers take an
optional `kernels` parameter. It selects other implementations of eleven
compute kernels: the DFT prediction (`dft`), the Hogbom and Asp model updates
(`hogbom`, `asp`), the uv <-> lm FFTs, and in the model update of a mosaic the
subtraction of many components by FFTs (`fft`), the gridder (`grid`), the
imaging-weight gridder (`weights`), the DFT imaging (`dft_image`), the
visibilities of point sources with the beam of each antenna (`vis`), the
gridder with the beams of the antennas (`aw`), and the functions of the gridders
with layers in w for all their layers and FFTs (`aw_image`, `w_image`). The
default, `None`, runs the reference kernels, as without the parameter.

| kernel      | implementations              |
|-------------|------------------------------|
| `dft`       | `ref`, `fast`, `gpu`         |
| `hogbom`    | `ref`, `fast`, `gpu`         |
| `asp`       | `ref`, `fast`, `gpu`         |
| `fft`       | `ref`, `gpu`                 |
| `grid`      | `ref`, `fast`, `gpu`, `ref1` |
| `weights`   | `ref`, `fast`, `gpu`         |
| `dft_image` | `ref`, `fast`, `gpu`         |
| `vis`       | `ref`, `fast`, `gpu`         |
| `aw`        | `ref`, `fast`                |
| `aw_image`  | `ref`, `gpu`                 |
| `w_image`   | `ref`, `gpu`                 |

```python
image_cube_single_field(..., kernels="fast")  # every fast CPU kernel
image_cube_single_field(
    ...,
    kernels={
        "selection": "fast,hogbom=gpu",  # fast CPU kernels, Hogbom on the GPU
        "gpu_memory_limit": "50%",  # at most half of the GPU's memory per call
        "trace": "kernel-trace",  # one JSON line per kernel call, in this directory
    },
)
```

- The `fast` kernels are built with the package (Linux x86_64 and aarch64, macOS arm64). The `gpu` kernels need
  CuPy, which the `gpu` extra installs on Linux x86_64 and aarch64: `pip install "astroviper[gpu]"`.
  `asp=gpu` also needs its host module, `_aspclean_dev_ext`,
  `dft_image=gpu` the fast imager, `dft_image=fast`, and `vis=gpu` needs
  `vis=fast`; all three are built with the fast kernels on Linux.
  `python -m astroviper._kernels --report` shows what an installation holds.
- Results: bit for bit the reference's, except `dft=fast`, `dft=gpu` (which
  writes `dft=fast`'s bytes, or the reference's when `dft=fast` is not
  built), `fft=gpu`, `dft_image=fast` (its engine XA, on
  image grids that fold into mirror classes, and its engine IR on a call with
  a kept sample with w != 0, whose small-angle tiles it evaluates in
  small-angle mode "P", with the function that the reference's Taylor
  polynomial truncates), `dft_image=gpu` (which writes the bytes of
  `dft_image=fast`'s engine IR), `vis=fast`, `vis=gpu`, `aw=fast`, `aw_image=gpu`
  and `w_image=gpu`, which agree with it to rounding.
  `grid=fast` and `grid=gpu` give the grids of `grid=ref1`, the reference
  gridder at one thread, bit for bit on the calls they take (the reference's
  grids at more than one thread change from run to run). A call they decline
  runs the reference as given, on `processing_function_threads` threads.
  `astroviper._kernels.fast.grid` lists the rules. `grid=gpu` declines two
  kinds of calls that imaging makes from real data: a float32 `weight`
  (natural weighting of data converted from an MSv2) and cube imaging's
  strided per-channel `vis_data`.
- A `gpu` call below its `gpu_min_size`, or that does not fit in its
  `gpu_memory_limit` or in the free device memory, runs on the CPU. So do all
  calls of the simulator with `vis=gpu`: they are in double precision, which
  `vis=gpu` hands over to `vis=fast`. The calls of `aw_image` and `w_image` on the
  CPU use the `aw`, `grid` and `fft` of the selection: `"fast,aw_image=gpu"`.
- Every option that a driver takes is a field of its `kernels` parameter
  (the selection, `gpu_min_size`, `gpu_memory_limit` and `trace`), not an
  environment variable. The fast kernels' instruction-set option, `isa`, is
  taken only by `astroviper._kernels.impl`, for tests and benchmarks.
- `python -m astroviper._kernels --check "fast,hogbom=gpu"` checks a value
  before a long run: that it is valid, that what it selects is built, and that
  a `gpu` selection finds CuPy and its CUDA libraries (no GPU is used).
- The docstring of `astroviper._kernels` is the full reference: the grammar,
  every option with its unit and default, and the trace format.

## Imaging input validation

The cube and continuum workflows share three independent configuration checks
in `processing_functions/imaging/config_check`: residual settings, model-update
settings, and driver/output settings. They reject invalid explicit choices,
physical beam parameters, kernel recipes, control-array shapes, and unsupported
output representations before execution, without modifying caller parameters.
FITS output requires uniformly spaced channel centres; use Zarr for irregular
frequency axes.

Both Briggs weighting variants (`"briggs"` and `"briggs_abs"`) require an
explicit finite `robust` value in `[-2, 2]`; no robustness default is inferred.
For example, use `{"weighting": "briggs", "robust": 0.5}` when 0.5 is the
intended weighting choice. Missing or invalid values fail validation before
input reads, output creation, or graph execution.

Input metadata and generated task boundaries are checked before output writes
or graph execution when they become available. Continuum beam inference needs
only antenna metadata and runs before the first output write. Spectral preflight
uses selected frequency coordinates and equal sample weights, with a
column-normalized float64 rank test. It reads no bulk weights, flags, UVW, or
visibility arrays; its support and noise diagnostics are nominal equal-weight
estimates. Kernel-design
preflight reuses the production kernel cache. Direct entry points use
`input_checked=False`; validated callers pass `True` through the stack. The
configuration predicates are in the parameter-check package. Actual-product,
cache-consistency, and native-buffer guards remain active even for checked
calls. A mosaic needs `beam_models`, for a cube and for a continuum image.

See [the configuration-check tutorial](docs/processing_functions_tutorials/imaging/demo_config_check.ipynb)
for valid and invalid examples.
