// Copyright 2026 The HAMi Authors.
/* Libraries that need CUDA in their constructor, for test_lookup_while_loading. */
#define _GNU_SOURCE
#include <cuda.h>
#include <dlfcn.h>
#include <stdlib.h>

#ifdef PLUGIN
extern void plugin_loading(void);
__attribute__((constructor)) static void load_plugin(void) { plugin_loading(); }
#else
/* A libcuda.so.1 that looks symbols up while it is loaded. */
static void *driver;
static CUresult (*real_init)(unsigned int);

__attribute__((constructor)) static void load_driver(void) {
    CUresult (*init)(unsigned int) = dlsym(RTLD_DEFAULT, "cuInit");
    if (init == NULL || init(0) != CUDA_ERROR_NOT_INITIALIZED) abort();
    driver = dlopen(getenv("WSL_FIXTURE_DRIVER"), RTLD_NOW);
    real_init = dlsym(driver, "cuInit");
}

CUresult cuInit(unsigned int flags) { return real_init(flags); }

CUresult cuDeviceGetCount(int *count) {
    *count = 0;
    return CUDA_SUCCESS;
}

CUresult cuGetProcAddress_v2(const char *name, void **entry, int version, cuuint64_t flags,
                             CUdriverProcAddressQueryResult *status) {
    (void)name; (void)version; (void)flags;
    *entry = dlsym(driver, "cuInit");
    *status = CU_GET_PROC_ADDRESS_SUCCESS;
    return *entry == (void *)real_init ? CUDA_SUCCESS : CUDA_ERROR_UNKNOWN;
}
#endif
