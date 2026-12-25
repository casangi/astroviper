# The fast calculate_visibilities (kernels="vis=fast"), see __init__.py. src/beam_model.cpp
# includes the source of the reference's beam models (read only).
astroviper_add_fast_kernel_module(
    NAME _vis_fast_ext
    PROBE probe.cpp
    SOURCES src/vis_fast.cpp
            src/vis_generic.cpp
            src/beam_model.cpp
            python/bindings.cpp
    AVX2_SOURCES src/vis_avx2.cpp
    INCLUDE_DIRS ${PROJECT_SOURCE_DIR}/src/astroviper/processing_functions/antenna_beams/beam_model_cpp/include
)
