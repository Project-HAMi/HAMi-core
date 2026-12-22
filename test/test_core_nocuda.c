/*
 * Copyright 2026 Project-HAMi Authors.
 *
 * HAMi-core without libcuda.so.1 (graphics-only container): every CUDA
 * entry stays NULL, so the exported API reports no CUDA device and never
 * calls the driver.
 */
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "include/hami_core_export.h"
#include "include/libvgpu.h"
#include "include/libcuda_hook.h"

cuda_entry_t cuda_library_entry[CUDA_ENTRY_END];
static int failures;

static void check(int condition, const char *message) {
    if (!condition) {
        fprintf(stderr, "FAIL %s\n", message);
        failures++;
    }
}

int cuda_driver_loaded(void) {
    return 0;
}

static void no_driver(const char *name) {
    fprintf(stderr, "FAIL %s called without the CUDA driver\n", name);
    abort();
}

CUresult cuInit(unsigned int flags) {
    (void)flags;
    no_driver("cuInit");
    return CUDA_ERROR_UNKNOWN;
}

CUresult cuDeviceGetCount(int *count) {
    (void)count;
    no_driver("cuDeviceGetCount");
    return CUDA_ERROR_UNKNOWN;
}

CUresult cuDeviceGet(CUdevice *device, int ordinal) {
    (void)device;
    (void)ordinal;
    no_driver("cuDeviceGet");
    return CUDA_ERROR_UNKNOWN;
}

CUresult cuDeviceGetUuid(CUuuid *uuid, CUdevice dev) {
    (void)uuid;
    (void)dev;
    no_driver("cuDeviceGetUuid");
    return CUDA_ERROR_UNKNOWN;
}

nvmlReturn_t nvmlDeviceGetCount_v2(unsigned int *count) {
    (void)count;
    no_driver("nvmlDeviceGetCount_v2");
    return NVML_ERROR_UNKNOWN;
}

nvmlReturn_t nvmlDeviceGetHandleByIndex_v2(unsigned int index, nvmlDevice_t *device) {
    (void)index;
    (void)device;
    no_driver("nvmlDeviceGetHandleByIndex_v2");
    return NVML_ERROR_UNKNOWN;
}

nvmlReturn_t nvmlDeviceGetUUID(nvmlDevice_t device, char *uuid, unsigned int length) {
    (void)device;
    (void)uuid;
    (void)length;
    no_driver("nvmlDeviceGetUUID");
    return NVML_ERROR_UNKNOWN;
}

int main(void) {
    setenv("LIBCUDA_LOG_LEVEL", "0", 0);
    log_utils_init();
    check(hami_core_init() == -2, "no CUDA device without the driver");
    check(hami_core_init() == -2, "a later init gives the same answer");
    check(hami_core_nvml_to_cuda(0) == -1, "no NVML device maps to a CUDA ordinal");
    if (failures != 0) {
        fprintf(stderr, "%d assertion(s) failed\n", failures);
        return 1;
    }
    printf("core without CUDA test passed\n");
    return 0;
}
