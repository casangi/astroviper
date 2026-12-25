# The fast aw_projection_grid and aw_projection_degrid (kernels="aw=fast"), see __init__.py.
# src/aw_fast.cpp and python/bindings.cpp include the source and the binding of the reference
# (read only).
astroviper_add_fast_kernel_module(
    NAME _aw_fast_ext
    PROBE probe.cpp
    SOURCES src/aw_fast.cpp
            src/aw_generic.cpp
            python/bindings.cpp
    AVX2_SOURCES src/aw_avx2.cpp
)
