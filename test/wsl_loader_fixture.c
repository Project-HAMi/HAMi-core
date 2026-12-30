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

/* What a plugin looking up cuMemGetInfo_v2 through libcuda.so.1 got while
 * cuInit ran; test_wsl_loader_init checks it is HAMi's hook. */
static void *plugin_mem_get_info;

void *wsl_fixture_plugin_mem_get_info(void) { return plugin_mem_get_info; }

CUresult cuMemGetInfo_v2(size_t *free_bytes, size_t *total) {
    *free_bytes = 0;
    *total = 0;
    return CUDA_SUCCESS;
}

CUresult cuInit(unsigned int flags) {
    CUresult (*driver_init)(unsigned int) = NULL;
    const char *path = getenv("WSL_FIXTURE_DRIVER");
    void *driver;
    CUresult res;

    if (in_init) return CUDA_ERROR_NOT_INITIALIZED;
    in_init = 1;
    void *self = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    if (self != NULL) plugin_mem_get_info = dlsym(self, "cuMemGetInfo_v2");
    driver = path != NULL ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : NULL;
    if (driver != NULL)
        driver_init = (CUresult (*)(unsigned int))dlsym(driver, "cuInit");
    res = driver_init != NULL ? driver_init(flags) : CUDA_ERROR_NO_DEVICE;
    in_init = 0;
    return res;
}

CUresult cuDriverGetVersion(int *version) {
    if (in_init) return CUDA_ERROR_NOT_INITIALIZED;
    in_init = 1;
    const char *path = getenv("WSL_FIXTURE_DRIVER");
    void *driver = path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : NULL;
    CUresult (*query)(int *) = driver ? dlsym(driver, "cuDriverGetVersion") : NULL;
    CUresult res = query ? query(version) : CUDA_ERROR_NO_DEVICE;
    if (driver) dlclose(driver);
    in_init = 0;
    return res;
}

/* Returns the cuInit the loader found, so the test can check whose it is. */
CUresult cuGetExportTable(const void **table, const CUuuid *id) {
    const char *path = getenv("WSL_FIXTURE_DRIVER");
    void *driver = path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : NULL;
    (void)id;
    *table = driver ? dlsym(driver, "cuInit") : NULL;
    return *table ? CUDA_SUCCESS : CUDA_ERROR_NO_DEVICE;
}

CUresult cuDeviceGetCount(int *count) {
    *count = 0;
    return CUDA_SUCCESS;
}
