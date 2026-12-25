cmake_minimum_required(VERSION 3.15...3.27)
project(astroviper VERSION ${SKBUILD_PROJECT_VERSION} LANGUAGES CXX)

# All shared C++ / pybind11 build settings (C++ standard, reproducibility flags,
# threading, install rules) live in cmake/AstroviperPybind.cmake. Edit THAT file
# to change a compiler flag for every extension at once.
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(AstroviperPybind)

# Register each C++ extension. To add a new one: create its module directory
# (include/ src/ python/) with a CMakeLists.txt that calls
# astroviper_add_pybind_module(), then add one add_subdirectory() line here.
set(_av_imaging src/astroviper/processing_functions/imaging)
add_subdirectory(${_av_imaging}/model_update/deconvolvers/hogbom)
add_subdirectory(${_av_imaging}/model_update/deconvolvers/aspclean)
add_subdirectory(${_av_imaging}/model_update/deconvolvers/mtmfs)
add_subdirectory(${_av_imaging}/gridders/anti_alias/anti_alias_grid_cpp)
add_subdirectory(${_av_imaging}/gridders/aw_projection/aw_projection_grid_cpp)
add_subdirectory(${_av_imaging}/gridders/direct_fourier_transform/direct_fourier_transform_cpp)
add_subdirectory(${_av_imaging}/imaging_setup/imaging_weighting/grid_imaging_weights_cpp)
set(_av_image_analysis src/astroviper/processing_functions/image_analysis)
add_subdirectory(${_av_image_analysis}/psf_gaussian_fit_cpp)
add_subdirectory(src/astroviper/processing_functions/antenna_beams/beam_model_cpp)
add_subdirectory(src/astroviper/processing_functions/visibility_prediction/visibility_kernel_cpp)
# Fast kernels beside the reference ones, selected by the kernels parameter at run time.
add_subdirectory(src/astroviper/_kernels/fast)
# The build manifest, astroviper/_kernels/_build_info.py (`python -m astroviper._kernels --report`).
include(AstroviperBuildInfo)
