# Alternative kernels

The kernels in `processing_functions/` are the reference. This package has
faster implementations of the same functions, for the CPU (`fast/`) and the GPU
(`gpu/`). The `kernels` parameter of an application selects them. The docstring
of [`__init__.py`](__init__.py) is the full description of the parameter, its
options and the trace.

- `kernels=None` calls the reference and imports nothing from this package.
- The reference does not depend on this package. Do not change a reference
  kernel for a fast one.
- **Results.** An implementation gives the results of the reference bit for bit,
  or its docstring gives the bound of the difference. A test proves this.
- **Calls that it cannot take.** An implementation that cannot run a call, for
  example because of its dtype, its strides or the free GPU memory, hands it
  to the reference or to the CPU version before it writes anything.
- **Memory.** `asp=fast` and `asp=gpu` need one array more than the reference: a copy
  of the residual and the model of each plane that they clean. From it a plane runs
  again if its fast sums do not decide a stop test. `deconvolver_bytes` counts it.
- **Options** are fields of `kernels`, never environment variables.
- CuPy is optional. Import it only when a GPU kernel is selected.
- `fast/common/` has the headers that the fast kernels share: selection of the
  instruction set, strict floating point, checks of the arguments.

## Add an implementation

1. Give it the signature of the reference entry.
2. Register it in `_switch.py`.
3. Add it to the tables in the docstring of `__init__.py` and in `README.md`.
4. Test it against the reference in `tests/unit/kernels/`, with calls that it
   takes and calls that it hands over.

```bash
pytest tests/unit/kernels
pytest -p tests.kernels_plugin --kernels=hogbom=fast tests/unit/processing_functions
python -m astroviper._kernels --report
```
