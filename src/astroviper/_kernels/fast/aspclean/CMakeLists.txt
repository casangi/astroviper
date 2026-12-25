# The fast Asp model update (kernels="asp=fast"), see __init__.py. It
# has no AVX2 unit. The reference's headers (asp_clean.hpp, asp_storage.hpp and
# asp_lbfgs.hpp) are read from its include directory, and those of the FFTs, the
# threads and the work arrays from processing_functions/include.
astroviper_add_fast_kernel_module(
    NAME _aspclean_fast_ext
    PROBE probe.cpp
    SOURCES src/asp_clean_fast.cpp
            python/bindings.cpp
    INCLUDE_DIRS ${PROJECT_SOURCE_DIR}/src/astroviper/processing_functions/imaging/model_update/deconvolvers/aspclean/include
)

# The host side of asp=gpu (astroviper._kernels.gpu.aspclean): the same sources
# compiled again with their ASP_DEVICE blocks (include/asp_device.hpp), and the
# executor of stage 2's device passes (src/asp_gpu_exec.cpp), whose tables of
# pocketfft's plans read the 2-D transforms of include/asp_fft.hpp; CUDA is
# reached at run time through the driver that CuPy has loaded, so no CUDA
# toolkit is needed to build it. Linux x86-64 and AArch64 (macOS has no CUDA:
# the module is not built there, which _build_info records). The two modules define
# the same names (template instantiations, the std::thread state types of the
# cube driver, which libstdc++ keeps public) with other code and layouts, so
# the dev module's dynamic symbol table exports PyInit_* alone
# (dev_exports.map): no definition of one can bind to a call of the other.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|aarch64|arm64)$")
    astroviper_add_fast_kernel_module(
        NAME _aspclean_dev_ext
        PROBE probe_dev.cpp
        SOURCES src/asp_clean_fast.cpp
                python/bindings.cpp
                src/asp_gpu_exec.cpp
        INCLUDE_DIRS ${PROJECT_SOURCE_DIR}/src/astroviper/processing_functions/imaging/model_update/deconvolvers/aspclean/include
    )
    if(TARGET _aspclean_dev_ext)
        target_compile_definitions(_aspclean_dev_ext PRIVATE ASP_DEVICE=1)
        target_link_libraries(_aspclean_dev_ext PRIVATE ${CMAKE_DL_LIBS})
        set(_av_dev_exports "${CMAKE_CURRENT_SOURCE_DIR}/dev_exports.map")
        target_link_options(_aspclean_dev_ext PRIVATE "LINKER:--version-script=${_av_dev_exports}")
        set_property(TARGET _aspclean_dev_ext APPEND PROPERTY LINK_DEPENDS "${_av_dev_exports}")
    endif()
else()
    message(STATUS "AstroVIPER: _aspclean_dev_ext (asp=gpu's host module) is not built: "
                   "no CUDA on ${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_PROCESSOR}")
    _av_record_skipped(_aspclean_dev_ext "no CUDA on ${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_PROCESSOR}")
endif()
