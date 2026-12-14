#pragma once

// The CUDA driver's entry points that asp=gpu's host module (_aspclean_dev_ext)
// calls, reached at run time through the driver that CuPy has already loaded:
// no CUDA toolkit, header or library is needed to build the module, and
// nothing here loads CUDA into a process that has not.
//
// load() opens libcuda.so.1 with RTLD_NOW | RTLD_NOLOAD, which succeeds only
// when the library is already in the process (CuPy loads it when it opens the
// device), and resolves six entry points by plain dlsym, under their exported
// names (the _v2 ones are the 64-bit-pointer copies that cuda.h maps the plain
// names to):
//   cuLaunchKernel, cuMemcpyHtoDAsync_v2, cuMemcpyDtoHAsync_v2,
//   cuStreamSynchronize, cuCtxSetCurrent, cuGetErrorName.
// The handle is never closed: the driver stays loaded for the process.
//
// The types are declared here as the driver's ABI has them (cuda.h): CUresult
// an int (0 is CUDA_SUCCESS), contexts, functions and streams opaque pointers,
// a device pointer a 64-bit integer.

#include <dlfcn.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <type_traits>

namespace cudadrv {

using CUresult = int;
using CUdeviceptr = std::uint64_t;
using CUcontext = struct CUctx_st*;
using CUfunction = struct CUfunc_st*;
using CUstream = struct CUstream_st*;

constexpr CUresult kSuccess = 0;  // CUDA_SUCCESS

struct Driver {
    CUresult (*launch_kernel)(CUfunction f, unsigned int grid_x, unsigned int grid_y, unsigned int grid_z,
                              unsigned int block_x, unsigned int block_y, unsigned int block_z,
                              unsigned int shared_bytes, CUstream stream, void** params, void** extra) = nullptr;
    CUresult (*memcpy_htod_async)(CUdeviceptr dst, const void* src, std::size_t bytes, CUstream stream) = nullptr;
    CUresult (*memcpy_dtoh_async)(void* dst, CUdeviceptr src, std::size_t bytes, CUstream stream) = nullptr;
    CUresult (*stream_synchronize)(CUstream stream) = nullptr;
    CUresult (*ctx_set_current)(CUcontext context) = nullptr;
    CUresult (*get_error_name)(CUresult error, const char** name) = nullptr;

    // The driver's name of `error` (such as CUDA_ERROR_INVALID_VALUE), or its
    // number when the driver does not know it.
    std::string error_name(CUresult error) const {
        const char* name = nullptr;
        if (get_error_name != nullptr && get_error_name(error, &name) == kSuccess && name != nullptr)
            return name;
        return "CUresult " + std::to_string(error);
    }
};

namespace detail {

struct Loaded {
    Driver driver;
    std::string error;  // empty: loaded
};

inline Loaded open_driver() {
    Loaded loaded;
    void* handle = ::dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    if (handle == nullptr) {
        const char* why = ::dlerror();
        loaded.error = std::string("the CUDA driver (libcuda.so.1) is not loaded in this process; CuPy loads it "
                                   "when it opens the device") +
                       (why != nullptr ? std::string(": ") + why : std::string());
        return loaded;
    }
    auto resolve = [&](const char* name, auto& entry) {
        ::dlerror();
        void* symbol = ::dlsym(handle, name);
        if (symbol == nullptr && loaded.error.empty())
            loaded.error = std::string("the CUDA driver has no entry point ") + name;
        entry = reinterpret_cast<std::remove_reference_t<decltype(entry)>>(symbol);
    };
    Driver& d = loaded.driver;
    resolve("cuLaunchKernel", d.launch_kernel);
    resolve("cuMemcpyHtoDAsync_v2", d.memcpy_htod_async);
    resolve("cuMemcpyDtoHAsync_v2", d.memcpy_dtoh_async);
    resolve("cuStreamSynchronize", d.stream_synchronize);
    resolve("cuCtxSetCurrent", d.ctx_set_current);
    resolve("cuGetErrorName", d.get_error_name);
    if (!loaded.error.empty()) loaded.driver = Driver{};
    return loaded;
}

}  // namespace detail

// The driver's entry points, or null with `error` set when the driver is not
// loaded or lacks one of them. Tried again on each call until it succeeds (a
// process may load the driver later); thread-safe.
inline const Driver* load(std::string& error) {
    static std::mutex mutex;
    static detail::Loaded loaded{Driver{}, "not loaded"};
    std::lock_guard<std::mutex> hold(mutex);
    if (!loaded.error.empty()) loaded = detail::open_driver();
    error = loaded.error;
    return loaded.error.empty() ? &loaded.driver : nullptr;
}

}  // namespace cudadrv
