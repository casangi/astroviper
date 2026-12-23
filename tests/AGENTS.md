# Tests

[README.md](README.md) explains pytest and the fixtures.
[CONTINUUM_TESTING.md](CONTINUUM_TESTING.md) lists the tests of the continuum
imager.

| Folder | Contents |
| --- | --- |
| `unit/` | Fast tests. The folders are those of `src/astroviper/` |
| `unit/kernels/` | Alternative kernels against the reference |
| `component/` | Science validation from the data to the image; slow, downloads data |
| `benchmark/` | Time and memory |
| `utils/` | Shared fixtures and images |

- The test of `src/astroviper/a/b.py` is `tests/unit/a/test_b.py`.
- Test the result against a known truth: an analytic value, a direct
  calculation, or the output of CASA. A test that only calls a function finds
  no errors.
- Use small arrays in unit tests. Use different sizes for `l` and `m`, more than
  one time and polarization, and values that are not the defaults, so that a
  transposed axis or a lost argument fails.
- Test that a refused call changes no output.

## Tests of the structure

These read the source. If one fails, change the code, not the test.

| Test | Rule |
| --- | --- |
| `unit/test_layer_rule.py` | Imports go down only; who can import the stage packages |
| `unit/test_fft_module_rule.py` | FFTs only through `processing_functions/fft.py` |
| `unit/test_agents_files.py` | Each `AGENTS.md` is in the table of the top one; its links exist |
| `unit/kernels/test_kernels_threading.py` | `kernels` reaches each kernel |
| `unit/processing_functions/test_kernel_thread_counts.py` | Kernels use the thread count that they get |
| `unit/distributed_applications/test_processing_function_threads.py` | The thread count reaches each kernel and FFT |
| `unit/processing_functions/imaging/test_interface_contracts.py` | Each imager, gridder and deconvolver obeys its interface |
| `unit/distributed_applications/imaging/test_parameter_json.py` | Each application has its schema |

## Options

```bash
pytest tests/unit/kernels --kernels-isa=generic   # baseline instruction set
pytest -p tests.kernels_plugin --kernels=hogbom=fast tests/unit   # a suite on a fast kernel
pytest --cov=astroviper tests/unit
```
