// Copyright 2026 The HAMi Authors.
// Run with libvgpu.so preloaded. Equal cuCtxCreate signatures must preserve
// the context API version and compatibility with a legacy 4 KiB allocation.
#define _GNU_SOURCE
#include <cuda.h>
#include <dlfcn.h>
#include <stdio.h>

typedef CUresult (CUDAAPI *lookup_fn)(const char *, void **, int, cuuint64_t);
typedef CUresult (CUDAAPI *lookup_v2_fn)(const char *, void **, int, cuuint64_t,
                                        CUdriverProcAddressQueryResult *);
typedef CUresult (CUDAAPI *create_fn)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (CUDAAPI *legacy_alloc_fn)(unsigned int *, unsigned int);
typedef CUresult (CUDAAPI *legacy_free_fn)(unsigned int);

/** Check real driver context semantics through both hooked lookup APIs. */
int main(void) {
    if (cuInit(0) != CUDA_SUCCESS) {
        fprintf(stderr, "SKIP: no usable NVIDIA GPU\n");
        return 77;
    }
    void *driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (driver == NULL) return 1;
    lookup_fn lookup = (lookup_fn)dlsym(driver, "cuGetProcAddress");
    lookup_v2_fn lookup_v2 = (lookup_v2_fn)dlsym(driver, "cuGetProcAddress_v2");
    // Bare cuMemAlloc/cuMemFree retain the pre-3.2 pointer ABI and are not hooked.
    legacy_alloc_fn allocate = (legacy_alloc_fn)dlsym(driver, "cuMemAlloc");
    legacy_free_fn release = (legacy_free_fn)dlsym(driver, "cuMemFree");
    if (lookup == NULL || lookup_v2 == NULL || allocate == NULL || release == NULL) return 1;
    CUdevice device;
    if (cuDeviceGet(&device, 0) != CUDA_SUCCESS) return 1;
    const int versions[] = {2000, 3010, 3019, 3020};
    int failures = 0;
    for (int v2 = 0; v2 <= 1; v2++) {
        for (size_t i = 0; i < sizeof(versions) / sizeof(versions[0]); i++) {
            void *entry = NULL;
            CUdriverProcAddressQueryResult status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
            CUresult result = v2 ? lookup_v2("cuCtxCreate", &entry, versions[i], 0, &status)
                                 : lookup("cuCtxCreate", &entry, versions[i], 0);
            if (result != CUDA_SUCCESS || entry == NULL ||
                (v2 && status != CU_GET_PROC_ADDRESS_SUCCESS)) return 1;
            CUcontext context = NULL;
            if (((create_fn)entry)(&context, 0, device) != CUDA_SUCCESS) return 1;
            unsigned int api_version = 0;
            CUresult query = cuCtxGetApiVersion(context, &api_version);
            unsigned int pointer = 0;
            CUresult allocation = allocate(&pointer, 4096);
            int legacy = versions[i] < 3020;
            if (query != CUDA_SUCCESS || api_version != (legacy ? 3010u : 3020u) ||
                allocation != (legacy ? CUDA_SUCCESS : CUDA_ERROR_INVALID_CONTEXT)) {
                fprintf(stderr, "FAIL lookup_v2=%d version=%d api=%u allocation=%d\n",
                        v2, versions[i], api_version, allocation);
                failures++;
            }
            if (allocation == CUDA_SUCCESS && release(pointer) != CUDA_SUCCESS) failures++;
            if (cuCtxDestroy(context) != CUDA_SUCCESS) failures++;
        }
    }
    dlclose(driver);
    return failures ? 1 : 0;
}
