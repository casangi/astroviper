"""
GPU kernels (CuPy raw kernels) selected by ``kernels="<kernel>=gpu"``.

They are alternatives to the reference extensions, which stay untouched, beside
the fast CPU kernels (``astroviper._kernels.fast``). Layout::

    gpu/_runtime.py     CuPy, the device, its free memory, the NVRTC modules
    gpu/hogbom.py       hogbom=gpu: clean_cube, clean_cube_many_threads
    gpu/fft.py          fft=gpu: ifft_uv_to_lm, fft_lm_to_uv, subtract_convolution
                        (CuPy's cuFFT)
    gpu/aspclean.py     asp=gpu: clean, clean_cube (Hogbom runs on the device,
                        driven by _aspclean_dev_ext through the CUDA driver)
    gpu/grid.py         grid=gpu: anti_alias_grid, anti_alias_grid_uv_sampling,
                        anti_alias_degrid (cuda/grid_exact.cu, bit for bit)
    gpu/dft.py          dft=gpu: dft_predict (the exact direct sum on the device,
                        dft=fast's bytes; dft=fast runs the calls it routes)
    gpu/_dft_s.py       dft=gpu's route gpu_s: dft=fast's path S on the device,
                        its bytes (cuda/dft_separable.cu; private)
    gpu/weights.py      weights=gpu: grid_imaging_weights, degrid_imaging_weights
                        (cuda/weights_exact.cu, bit for bit)
    gpu/dft_image.py    dft_image=gpu: dft_image, dft_image_uv_sampling (the
                        exact DFT imaging on the device, the fast imager's
                        engine IR bytes; needs that imager, whose engine IR
                        runs the calls it routes)
    gpu/vis.py          vis=gpu: calculate_visibilities (cuda/vis.cu, in single
                        precision; needs vis=fast, which runs the calls it routes)
    gpu/aw_image.py     aw_image=gpu: aw_projection_image, aw_projection_predict
                        (all w layers of the gridder with the beams of the antennas)
    gpu/w_image.py      w_image=gpu: w_projection_image, w_projection_predict (the
                        same for the gridder with a kernel along w)
    gpu/_layers.py      what aw_image=gpu and w_image=gpu share (cuda/layers.cu;
                        private); fft=gpu runs subtract_convolution with it, too
    gpu/prewarm.py      python -m astroviper._kernels.gpu.prewarm
    gpu/cuda/*.cu       the kernel sources: package data, compiled at first use
    gpu/cuda/*.cuh      a prelude put before a source: exact_fp.cuh, the exact
                        IEEE helpers, and dft_phasor.cuh, the DFT's cos/sin of
                        turns (Device.module(..., prelude=...))

Importing this package imports neither CuPy nor any CUDA library: CuPy is
imported at the first call that runs on the GPU (``_runtime.require_device``),
and a call that needs it raises ``RuntimeError`` when it is missing. The
sources are compiled by NVRTC at the first call (or loaded from CuPy's cache,
``CUPY_CACHE_DIR``): no CUDA toolkit is needed to build or install the
package. Install CuPy with the ``gpu`` extra, ``pip install 'astroviper[gpu]'``
(cupy-cuda13x with its NVRTC; Linux x86-64 and aarch64), only where the GPU is used: once
CuPy can find its CUDA libraries (installed with it, or under ``CUDA_PATH``),
every process that imports zarr, which imports CuPy, maps some of them, about
160 MB of host memory per process (Dask workers included) whatever
``kernels`` selects.
"""
