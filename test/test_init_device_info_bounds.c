/*
 * Copyright 2026 Project-HAMi Authors.
 *
 * GPU-free regression test for init_device_info() bounds checking.
 *
 * shared_region_t stores uuids[CUDA_DEVICE_MAX_COUNT] immediately before
 * limit[CUDA_DEVICE_MAX_COUNT]. When nvmlDeviceGetCount_v2 reports more than
 * CUDA_DEVICE_MAX_COUNT devices, init_device_info() must clamp the count to
 * CUDA_DEVICE_MAX_COUNT instead of writing past uuids[] into limit[].
 */
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define NVML_NO_UNVERSIONED_FUNC_DEFS
#include <nvml.h>

#include "multiprocess/multiprocess_memory_limit.h"

struct nvmlDevice_st {
    unsigned int index;
};

static struct nvmlDevice_st g_stub_devs[CUDA_DEVICE_MAX_COUNT + 8];
static unsigned int g_reported_count;
static unsigned int g_handle_calls;
static unsigned int g_oob_handle_calls;
static int failures;

unsigned int cuda_to_nvml_map(unsigned int cuda_dev) {
    return cuda_dev;
}

int setspec(void) {
    return 0;
}

nvmlReturn_t nvmlDeviceGetCount_v2(unsigned int *deviceCount) {
    *deviceCount = g_reported_count;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetHandleByIndex(unsigned int index,
                                        nvmlDevice_t *device) {
    g_handle_calls++;
    if (index >= CUDA_DEVICE_MAX_COUNT) {
        g_oob_handle_calls++;
    }
    if (index >= CUDA_DEVICE_MAX_COUNT + 8) {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    g_stub_devs[index].index = index;
    *device = &g_stub_devs[index];
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetUUID(nvmlDevice_t device, char *uuid_buf,
                               unsigned int length) {
    snprintf(uuid_buf, length, "GPU-TEST-%u", device->index);
    return NVML_SUCCESS;
}

static void check_case(const shared_region_t *region, unsigned int reported,
                       unsigned int expected) {
    unsigned int i;
    int rc;

    g_reported_count = reported;
    g_handle_calls = 0;
    g_oob_handle_calls = 0;

    for (i = 0; i < CUDA_DEVICE_MAX_COUNT; i++) {
        uint64_t canary = 0x1122334455667700ULL + i;
        if (set_current_device_memory_limit(i, canary) != 0) {
            fprintf(stderr, "case(%u): set limit[%u] failed\n", reported, i);
            failures++;
        }
    }

    rc = init_device_info();
    if (rc != 0) {
        fprintf(stderr, "case(%u): init_device_info returned %d, expected 0\n",
                reported, rc);
        failures++;
    }
    if (g_oob_handle_calls != 0) {
        fprintf(stderr,
                "case(%u): nvmlDeviceGetHandleByIndex called %u times OOB\n",
                reported, g_oob_handle_calls);
        failures++;
    }
    if (g_handle_calls != expected) {
        fprintf(stderr,
                "case(%u): nvmlDeviceGetHandleByIndex called %u times, "
                "expected %u\n", reported, g_handle_calls, expected);
        failures++;
    }
    if (region->device_num != expected) {
        fprintf(stderr,
                "case(%u): shared_region->device_num=%" PRIu64 ", expected %u\n",
                reported, region->device_num, expected);
        failures++;
    }

    for (i = 0; i < expected; i++) {
        char want[NVML_DEVICE_UUID_V2_BUFFER_SIZE];
        snprintf(want, sizeof(want), "GPU-TEST-%u", i);
        if (strcmp(region->uuids[i], want) != 0) {
            fprintf(stderr, "case(%u): uuids[%u]='%s', expected '%s'\n",
                    reported, i, region->uuids[i], want);
            failures++;
        }
    }

    for (i = 0; i < CUDA_DEVICE_MAX_COUNT; i++) {
        uint64_t canary = 0x1122334455667700ULL + i;
        uint64_t got = get_current_device_memory_limit(i);
        if (got != canary) {
            fprintf(stderr,
                    "case(%u): limit[%u] corrupted: got 0x%016" PRIx64
                    ", expected 0x%016" PRIx64 "\n",
                    reported, i, got, canary);
            failures++;
        }
    }
}

int main(void) {
    char cache_path[] = "/tmp/hami-init-device-info.XXXXXX";
    int cache_fd;
    int map_fd;
    void *mapped;
    const shared_region_t *region;

    cache_fd = mkstemp(cache_path);
    if (cache_fd < 0) {
        perror("mkstemp(shared-region cache)");
        return 1;
    }
    close(cache_fd);
    unlink(cache_path);
    if (setenv(MULTIPROCESS_SHARED_REGION_CACHE_ENV, cache_path, 1) != 0 ||
        setenv("LIBCUDA_LOG_LEVEL", "0", 1) != 0) {
        perror("setenv");
        return 1;
    }

    log_utils_init();
    ensure_initialized();

    map_fd = open(cache_path, O_RDONLY);
    if (map_fd < 0) {
        perror("open(shared-region cache)");
        unlink(cache_path);
        return 1;
    }
    mapped = mmap(NULL, sizeof(shared_region_t), PROT_READ, MAP_SHARED,
                  map_fd, 0);
    close(map_fd);
    if (mapped == MAP_FAILED) {
        perror("mmap(shared-region cache)");
        unlink(cache_path);
        return 1;
    }
    region = mapped;

    check_case(region, CUDA_DEVICE_MAX_COUNT + 4, CUDA_DEVICE_MAX_COUNT);
    check_case(region, CUDA_DEVICE_MAX_COUNT, CUDA_DEVICE_MAX_COUNT);
    check_case(region, 3, 3);
    check_case(region, 0, 0);

    munmap(mapped, sizeof(shared_region_t));
    unlink(cache_path);

    if (failures != 0) {
        fprintf(stderr, "%d init_device_info bounds assertion(s) failed\n",
                failures);
        return 1;
    }
    puts("init_device_info bounds tests passed");
    return 0;
}
