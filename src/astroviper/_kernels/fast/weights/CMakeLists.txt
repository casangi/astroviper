# The fast imaging-weight gridder and degridder (kernels="weights=fast"), see
# __init__.py. It has no AVX2 unit: its work is loads, compares and the
# reference's own additions in order, which vectors would not shorten.
astroviper_add_fast_kernel_module(
    NAME _weights_fast_ext
    PROBE probe.cpp
    SOURCES src/weights_fast.cpp
            python/bindings.cpp
)
