# Fast CPU kernels selected at run time by the kernels parameter (see
# cmake/AstroviperKernels.cmake). Each kernel is a subdirectory whose
# CMakeLists.txt calls astroviper_add_fast_kernel_module(); register it with one
# add_subdirectory() line below. With ASTROVIPER_BUILD_FAST_KERNELS=OFF nothing
# here is configured and the build is the reference tree alone.
include(AstroviperKernels)

if(NOT ASTROVIPER_BUILD_FAST_KERNELS)
    message(STATUS "AstroVIPER: fast kernels are not built (ASTROVIPER_BUILD_FAST_KERNELS=OFF)")
    foreach(_module IN ITEMS _aspclean_fast_ext _aw_fast_ext _dft_fast_ext _dft_image_fast_ext
                             _grid_fast_ext _hogbom_fast_ext _vis_fast_ext _weights_fast_ext
                             _aspclean_dev_ext)
        _av_record_skipped(${_module} "ASTROVIPER_BUILD_FAST_KERNELS=OFF")
    endforeach()
    return()
endif()
add_subdirectory(aspclean)
add_subdirectory(aw)
add_subdirectory(dft)
add_subdirectory(dft_image)
add_subdirectory(grid)
add_subdirectory(hogbom)
add_subdirectory(vis)
add_subdirectory(weights)
