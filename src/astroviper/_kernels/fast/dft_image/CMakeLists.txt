# The fast DFT imager (dft_image and dft_image_uv_sampling), see __init__.py.
# The fast dft module's headers and its copy of the reference's phasors
# (fast/dft/include/dft_fast.hpp, dft_s_kernels.hpp, src/dft_s_kernels.inc)
# are read only, by relative includes.
astroviper_add_fast_kernel_module(
    NAME _dft_image_fast_ext
    PROBE probe.cpp
    SOURCES src/dft_image.cpp
            src/dft_image_generic.cpp
            python/bindings.cpp
    AVX2_SOURCES src/dft_image_avx2.cpp
)
