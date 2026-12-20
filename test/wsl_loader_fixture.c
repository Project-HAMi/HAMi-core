// Copyright 2026 The HAMi Authors.
/* Built as libcuda.so.1 for test_wsl_loader_init. Like libcuda.so.1 on WSL2,
 * it is only a loader: cuInit opens the real driver and looks cuInit up there
 * with dlsym. A lookup that returns the hook makes cuInit re-enter itself,
 * which is reported as an error instead of recursing until the stack ends. */
#define _GNU_SOURCE
#include <cuda.h>
#include <dlfcn.h>
#include <stdlib.h>

static __thread int in_init;

CUresult cuInit(unsigned int flags) {
    CUresult (*driver_init)(unsigned int) = NULL;
    const char *path = getenv("WSL_FIXTURE_DRIVER");
    void *driver;
    CUresult res;

    if (in_init) return CUDA_ERROR_NOT_INITIALIZED;
    in_init = 1;
    driver = path != NULL ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : NULL;
    if (driver != NULL)
        driver_init = (CUresult (*)(unsigned int))dlsym(driver, "cuInit");
    res = driver_init != NULL ? driver_init(flags) : CUDA_ERROR_NO_DEVICE;
    in_init = 0;
    return res;
}

CUresult cuDriverGetVersion(int *version) {
    *version = CUDA_VERSION;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetCount(int *count) {
    *count = 0;
    return CUDA_SUCCESS;
}
