/* The CUDA driver functions that Kokkos calls directly (Kokkos_Cuda_Instance.cpp), for the CUDA builds of
 * docker/archive.sh, which link this library in place of the driver's libcuda.so.1: each loads the driver on
 * its first call. The executables then start without an NVIDIA driver (mallard --version, the commands that
 * need no GPU, and an error from the CUDA runtime rather than from the dynamic loader); the CUDA runtime, linked
 * in statically, loads the driver itself. archive.sh fails when the executables need a driver function this
 * library does not define. */
#include <cuda.h>
#include <dlfcn.h>

static void * driver_function(const char * name) {
    static void * driver;
    if (!driver) driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    return driver ? dlsym(driver, name) : 0;
}

/* NAME is the API's name, which cuda.h may map to a versioned symbol (cuCtxPushCurrent: cuCtxPushCurrent_v2):
 * the library defines and looks up that symbol */
#define NAME_OF(name) #name
#define FORWARD(name, parameters, arguments)                                                                   \
    CUresult CUDAAPI name parameters {                                                                       \
        static CUresult(CUDAAPI * f) parameters;                                                             \
        if (!f) *(void **)&f = driver_function(NAME_OF(name));                                               \
        return f ? f arguments : CUDA_ERROR_NO_DEVICE;                                                       \
    }

FORWARD(cuStreamGetCtx, (CUstream stream, CUcontext * context), (stream, context))
FORWARD(cuCtxPushCurrent, (CUcontext context), (context))
FORWARD(cuCtxGetDevice, (CUdevice * device), (device))
