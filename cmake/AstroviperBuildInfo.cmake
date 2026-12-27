# ---------------------------------------------------------------------------
# AstroviperBuildInfo.cmake
#
# Writes the build manifest astroviper/_kernels/_build_info.py: the platform and
# compiler of this build, and each fast kernel module built or skipped with its
# reason (recorded by cmake/AstroviperKernels.cmake), so that an installed
# package can say what it holds: `python -m astroviper._kernels --report`.
# pip shows a build's messages only with -v; the manifest outlives the build,
# in wheels and editable installs alike. Included last by the top-level
# CMakeLists.txt.
# ---------------------------------------------------------------------------
include_guard(GLOBAL)

function(_av_py_string out value)
    string(REPLACE "\\" "\\\\" value "${value}")
    string(REPLACE "\"" "\\\"" value "${value}")
    string(REPLACE "\n" " " value "${value}")
    set(${out} "\"${value}\"" PARENT_SCOPE)
endfunction()

set(_av_processor "${CMAKE_SYSTEM_PROCESSOR}")
if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    set(_av_processor "${CMAKE_OSX_ARCHITECTURES}")
endif()
get_property(_av_built GLOBAL PROPERTY _AV_BUILT_MODULES)
get_property(_av_skipped GLOBAL PROPERTY _AV_SKIPPED_MODULES)
if(EXISTS "/proc/driver/nvidia/version")
    set(_av_driver "True")
else()
    set(_av_driver "False")
endif()
if(ASTROVIPER_BUILD_FAST_KERNELS)
    set(_av_fast "True")
else()
    set(_av_fast "False")
endif()

_av_py_string(_platform "${CMAKE_SYSTEM_NAME} ${_av_processor}")
_av_py_string(_compiler "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
_av_py_string(_build_type "${CMAKE_BUILD_TYPE}")
set(_text "\"\"\"What this build of AstroVIPER's kernels holds (written by CMake: cmake/AstroviperBuildInfo.cmake).\n\n")
string(APPEND _text "``python -m astroviper._kernels --report`` prints it with what the running host offers.\n\"\"\"\n\n")
string(APPEND _text "PLATFORM = ${_platform}\nCOMPILER = ${_compiler}\nBUILD_TYPE = ${_build_type}\n")
string(APPEND _text "FAST_KERNELS = ${_av_fast}  # ASTROVIPER_BUILD_FAST_KERNELS\n")
string(APPEND _text "#: whether /proc/driver/nvidia/version existed on the build machine (wheels: never; informative only)\n")
string(APPEND _text "NVIDIA_DRIVER_AT_BUILD = ${_av_driver}\n")
string(APPEND _text "#: the fast kernel modules built\nBUILT = (")
foreach(_name IN LISTS _av_built)
    string(APPEND _text "\"${_name}\", ")
endforeach()
string(APPEND _text ")\n#: the fast kernel modules not built, with the reason\nSKIPPED = {\n")
foreach(_name IN LISTS _av_skipped)
    get_property(_reason GLOBAL PROPERTY _AV_SKIPPED_REASON_${_name})
    _av_py_string(_reason_py "${_reason}")
    string(APPEND _text "    \"${_name}\": ${_reason_py},\n")
endforeach()
string(APPEND _text "}\n")

file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/_build_info.py" "${_text}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/_build_info.py" DESTINATION astroviper/_kernels)
