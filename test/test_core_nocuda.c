/*
 * Copyright 2026 Project-HAMi Authors.
 *
 * HAMi-core without libcuda.so.1 (graphics-only container). NVML is
 * test/nvml_retry_fixture.c; every CUDA entry stays NULL.
 */
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "include/hami_core_export.h"
#include "include/libvgpu.h"
#include "include/libcuda_hook.h"
#include "multiprocess/multiprocess_memory_limit.h"

fp_dlsym real_dlsym = dlsym;
cuda_entry_t cuda_library_entry[CUDA_ENTRY_END];
static int failures;
static int post_init_calls;

static void check(int condition, const char *message) {
    if (!condition) {
        fprintf(stderr, "FAIL %s\n", message);
        failures++;
    }
}

int cuda_driver_loaded(void) {
    return 0;
}

/* Only the device map part of postInit. */
void ensure_post_init(void) {
    post_init_calls++;
    map_cuda_visible_devices();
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

/* UUID of NVML 1. */
static const uint8_t gpu1[16] = {0, 0, 0, 1};

/* The fixture fails the first nvmlInit. */
static void init_core(void) {
    check(hami_core_init() == -1, "first init is pending while nvmlInit fails");
    check(post_init_calls == 0, "no postInit before nvmlInit succeeds");
    check(hami_core_init() == 0, "init succeeds once nvmlInit does");
    check(post_init_calls == 1, "postInit runs once");
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "init";
    const char *visible = NULL;
    if (strcmp(mode, "reorder") == 0) visible = "1,0";
    else if (strcmp(mode, "stop") == 0) visible = "1,7,0";
    else if (strcmp(mode, "negative") == 0) visible = "1,-1,0";
    else if (strcmp(mode, "empty") == 0) visible = "";
    else if (strcmp(mode, "wide") == 0) visible = "16,0";
    else if (strcmp(mode, "uuid") == 0)
        visible = "GPU-00000001-0000-0000-0000-000000000000";
    else if (strcmp(mode, "mixed") == 0)
        visible = "1,GPU-00000000-0000-0000-0000-000000000000";

    char cache_path[] = "/tmp/hami-core-nocuda.XXXXXX";
    int fd = mkstemp(cache_path);
    if (fd < 0) {
        perror("mkstemp");
        return 1;
    }
    close(fd);
    unlink(cache_path);
    if (setenv(MULTIPROCESS_SHARED_REGION_CACHE_ENV, cache_path, 1) != 0 ||
        setenv("LIBCUDA_LOG_LEVEL", "0", 0) != 0 ||
        (strcmp(mode, "wide") == 0 && setenv("NVML_FIXTURE_COUNT", "17", 1) != 0) ||
        (visible != NULL && setenv("CUDA_VISIBLE_DEVICES", visible, 1) != 0)) {
        perror("setenv");
        return 1;
    }
    if (visible == NULL) unsetenv("CUDA_VISIBLE_DEVICES");
    log_utils_init();
    init_core();

    if (strcmp(mode, "init") == 0) {
        check(hami_core_init() == 0, "a later call stays initialized");
        check(post_init_calls == 1, "a later call does not run postInit again");
    } else if (strcmp(mode, "reorder") == 0) {
        check(hami_core_nvml_to_cuda(1) == 0, "NVML 1 is CUDA 0");
        check(hami_core_nvml_to_cuda(0) == 1, "NVML 0 is CUDA 1");
        check(hami_core_nvml_to_cuda(2) == -1, "an NVML index past the count is a miss");
        check(hami_core_cuda_index_for_uuid(gpu1) == 0, "the UUID of NVML 1 is CUDA 0");
        check(cuda_to_nvml_map(0) == 1, "CUDA 0 charges NVML 1");
        check(cuda_to_nvml_map(1) == 0, "CUDA 1 charges NVML 0");
    } else if (strcmp(mode, "identity") == 0) {
        check(hami_core_nvml_to_cuda(0) == 0, "NVML 0 is CUDA 0");
        check(hami_core_nvml_to_cuda(1) == 1, "NVML 1 is CUDA 1");
        check(hami_core_cuda_index_for_uuid(gpu1) == 1, "the UUID of NVML 1 is CUDA 1");
    } else if (strcmp(mode, "stop") == 0) {
        check(hami_core_nvml_to_cuda(1) == 0, "NVML 1 before the invalid entry is CUDA 0");
        check(hami_core_nvml_to_cuda(0) == -1, "NVML 0 after the invalid entry is hidden");
    } else if (strcmp(mode, "uuid") == 0) {
        check(hami_core_nvml_to_cuda(1) == -1, "a UUID entry leaves the device untracked");
        check(hami_core_nvml_to_cuda(0) == -1, "a UUID entry leaves every device untracked");
        check(cuda_to_nvml_map(0) == 0, "a UUID list keeps the identity map");
    } else if (strcmp(mode, "mixed") == 0) {
        check(cuda_to_nvml_map(0) == 1, "CUDA 0 charges NVML 1");
        check(cuda_to_nvml_map(1) != 1, "CUDA 1 does not share NVML 1's slot");
    } else if (strcmp(mode, "negative") == 0) {
        check(hami_core_nvml_to_cuda(1) == 0, "NVML 1 before the negative entry is CUDA 0");
        check(hami_core_nvml_to_cuda(0) == -1, "NVML 0 after the negative entry is hidden");
        check(cuda_to_nvml_map(0) == 1, "CUDA 0 charges NVML 1, the GPU the lookup returned");
    } else if (strcmp(mode, "empty") == 0) {
        check(hami_core_nvml_to_cuda(0) == -1, "an empty list hides NVML 0");
        check(hami_core_nvml_to_cuda(1) == -1, "an empty list hides NVML 1");
    } else if (strcmp(mode, "wide") == 0) {
        check(hami_core_nvml_to_cuda(16) == -1, "NVML 16 has no slot");
        check(hami_core_nvml_to_cuda(0) == 1, "NVML 0 after index 16 is CUDA 1");
        check(cuda_to_nvml_map(1) == 0, "CUDA 1 charges NVML 0");
        check(cuda_to_nvml_map(0) == 16, "CUDA 0 keeps NVML 16, which has no slot");
        check(nvml_to_cuda_map(0) == 1, "the reverse map sends NVML 0 to CUDA 1");
        check(add_gpu_device_memory_usage(getpid(), 0, 4096, 2) == -1,
              "CUDA 0 is not charged to another GPU's slot");
        check(add_gpu_device_memory_usage(getpid(), 1, 4096, 2) == 0, "CUDA 1 is charged");
        check(get_gpu_memory_usage(0) == 4096, "NVML 0 holds only CUDA 1's charge");
    } else {
        fprintf(stderr, "unknown mode %s\n", mode);
        return 1;
    }

    unlink(cache_path);
    if (failures != 0) {
        fprintf(stderr, "%s: %d assertion(s) failed\n", mode, failures);
        return 1;
    }
    printf("core without CUDA %s test passed\n", mode);
    return 0;
}
