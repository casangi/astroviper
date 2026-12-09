# The fast anti-aliasing gridder and degridder (kernels="grid=fast"), see __init__.py.
# The reference's kernel_lookup.hpp is included (read only) by src/grid_fast.cpp, a generic unit.
astroviper_add_fast_kernel_module(
    NAME _grid_fast_ext
    PROBE probe.cpp
    SOURCES src/grid_fast.cpp
            src/grid_fast_generic.cpp
            python/bindings.cpp
    AVX2_SOURCES src/grid_fast_avx2.cpp
    INCLUDE_DIRS ${PROJECT_SOURCE_DIR}/src/astroviper/processing_functions/imaging/gridders/anti_alias/anti_alias_grid_cpp/include
)
