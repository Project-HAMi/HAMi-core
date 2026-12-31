// Copyright 2026 The HAMi Authors.
/*
 * GPU-free test for the per-device count of allocations refused by the
 * memory limit (issue #477). It links the production allocator and shared
 * region, and reads the counters back from the cache file.
 */
#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>

#include "allocator/allocator.h"
#include "include/libcuda_hook.h"
#include "include/nvml_prefix.h"
#include <nvml.h>  // NOLINT(build/include_order)
#include "multiprocess/multiprocess_memory_limit.h"

_Static_assert(offsetof(shared_region_t, limit_refusals) ==
               offsetof(shared_region_t, reserved_tail) + sizeof(uint64_t),
               "the byte older libraries write must not reach the counters");

cuda_entry_t cuda_library_entry[CUDA_ENTRY_END];

/* CUDA_VISIBLE_DEVICES=<UUID of GPU 2>,<UUID of GPU 3>: CUDA devices 0 and 1
 * are NVML devices 2 and 3, found only by UUID. The map stub returns the CUDA
 * index unchanged, as the map does when a UUID could not be looked up. */
static const unsigned int kNvmlOf[] = {2, 3};
#define VISIBLE_COUNT ((int)(sizeof(kNvmlOf) / sizeof(kNvmlOf[0])))
#define LIMIT (64u << 20)
/* A CUDA device whose UUID NVML does not know (a lookup that fails). */
#define UNMATCHED_DEVICE 5

static int uuid_lookups;

unsigned int cuda_to_nvml_map(unsigned int cudadev) {
    return cudadev;
}

CUresult cuDeviceGet(CUdevice *device, int ordinal) {
    *device = ordinal;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetUuid(CUuuid *uuid, CUdevice dev) {
    memset(uuid, 0, sizeof(*uuid));
    uuid->bytes[0] = (char)(0x10 + dev);
    return CUDA_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetHandleByUUID(const char *uuid, nvmlDevice_t *device) {
    char want[48];

    uuid_lookups++;
    for (int i = 0; i < VISIBLE_COUNT; i++) {
        snprintf(want, sizeof(want),
                 "GPU-%02x000000-0000-0000-0000-000000000000", 0x10 + i);
        if (strcmp(uuid, want) == 0) {
            *device = (nvmlDevice_t)(uintptr_t)(kNvmlOf[i] + 1);
            return NVML_SUCCESS;
        }
    }
    return NVML_ERROR_NOT_FOUND;
}

nvmlReturn_t nvmlDeviceGetIndex(nvmlDevice_t device, unsigned int *index) {
    *index = (unsigned int)(uintptr_t)device - 1;
    return NVML_SUCCESS;
}

CUresult cuCtxGetDevice(CUdevice *device) {
    *device = 0;
    return CUDA_SUCCESS;
}

static int failures;
static const shared_region_t *file_view;

static void expect(const char *what, uint64_t got, uint64_t want) {
    if (got != want) {
        fprintf(stderr, "%s: got %" PRIu64 ", expected %" PRIu64 "\n", what, got, want);
        failures++;
    }
}

static uint64_t refusals(int nvmldev) {
    return atomic_load(&file_view->limit_refusals[nvmldev]);
}

static void release_half(void) {
    release_device_memory(0, LIMIT / 2);
}

/* Capture only the reservation, so a failed expectation still goes to stderr. */
static int reserve_and_check_log(size_t bytes, int expected_errors) {
    FILE *log = tmpfile();
    int saved = dup(STDERR_FILENO);
    if (log == NULL || saved < 0 || dup2(fileno(log), STDERR_FILENO) < 0)
        exit(1);
    int ret = reserve_device_memory(0, bytes);
    fflush(stderr);
    if (dup2(saved, STDERR_FILENO) < 0)
        exit(1);
    close(saved);

    char line[512];
    int errors = 0;
    rewind(log);
    while (fgets(line, sizeof(line), log) != NULL) {
        if (strstr(line, "Device 0 OOM") != NULL) errors++;
    }
    fclose(log);
    expect("OOM log lines per reservation", errors, expected_errors);
    return ret;
}

int main(void) {
    char cache_path[] = "/tmp/hami-limit-refusals.XXXXXX";
    int cache_fd = mkstemp(cache_path);

    if (cache_fd < 0) {
        perror("mkstemp(shared-region cache)");
        return 1;
    }
    close(cache_fd);
    unlink(cache_path);
    /* The fallback cases need the map built from indices; an inherited
     * UUID list would skip them. The UUID case below sets its own. */
    if (setenv(MULTIPROCESS_SHARED_REGION_CACHE_ENV, cache_path, 1) != 0 ||
        setenv("LIBCUDA_LOG_LEVEL", "0", 1) != 0 ||
        unsetenv("CUDA_VISIBLE_DEVICES") != 0) {
        perror("setenv");
        return 1;
    }

    log_utils_init();
    ensure_initialized();
    cache_fd = open(cache_path, O_RDWR);
    file_view = cache_fd < 0 ? MAP_FAILED :
        mmap(NULL, sizeof(shared_region_t), PROT_READ, MAP_SHARED, cache_fd, 0);
    if (file_view == MAP_FAILED) {
        perror("map shared-region cache");
        return 1;
    }
    expect("file minor version", file_view->minor_version, MINOR_VERSION);
    if (set_current_device_memory_limit(0, LIMIT) != 0 ||
        set_current_device_memory_limit(1, LIMIT) != 0) {
        fprintf(stderr, "set_current_device_memory_limit failed\n");
        return 1;
    }

    /* A reservation that fits is not a refusal. */
    expect("reserve under limit", reserve_device_memory(0, LIMIT / 2), 0);
    expect("refusals after success", refusals(2), 0);

    /* Each refused call counts once, on the GPU its UUID names, whatever its
     * retries; never on the CUDA index the map gives. */
    expect("reserve over limit", reserve_and_check_log(LIMIT, 1) != 0, 1);
    expect("refusals after reserve", refusals(2), 1);
    expect("CUDA index untouched", refusals(0), 0);
    expect("oom_check over limit", oom_check(0, LIMIT), 1);
    expect("refusals after oom_check", refusals(2), 2);
    expect("module over limit", reserve_module_memory(0, LIMIT) != CUDA_SUCCESS, 1);
    expect("refusals after module", refusals(2), 3);
    expect("other device untouched", refusals(3), 0);

    /* A call that the reclaim hook lets through on retry is not counted. */
    allocator_set_reclaim_hook(release_half);
    expect("reserve after reclaim", reserve_and_check_log(LIMIT * 3 / 4, 0), 0);
    allocator_set_reclaim_hook(NULL);
    expect("refusals after reclaim", refusals(2), 3);
    release_device_memory(0, LIMIT * 3 / 4);

    expect("second device over limit", reserve_device_memory(1, LIMIT * 2) != 0, 1);
    expect("second device refusals", refusals(3), 1);

    /* An older library attaching writes one byte at its own end of region. */
    if (pwrite(cache_fd, "\0", 1, offsetof(shared_region_t, reserved_tail)) != 1) {
        perror("pwrite");
        failures++;
    }
    expect("refusals after old attach", refusals(2), 3);

    /* A matched device is looked up once; later refusals use the match. */
    expect("UUID lookups for two devices", uuid_lookups, 2);

    /* Without a UUID match the map is used, and the lookup is tried again. */
    count_memory_refusal(UNMATCHED_DEVICE);
    count_memory_refusal(UNMATCHED_DEVICE);
    expect("unmatched device falls back to the map", refusals(UNMATCHED_DEVICE), 2);
    expect("unmatched lookup retried", uuid_lookups, 4);

    /* With UUIDs in CUDA_VISIBLE_DEVICES the map is identity and may name
     * another GPU: a refusal whose lookup fails is not counted at all. */
    setenv("CUDA_VISIBLE_DEVICES", "GPU-a2000000,GPU-a3000000", 1);
    count_memory_refusal(UNMATCHED_DEVICE);
    expect("unverified map not used", refusals(UNMATCHED_DEVICE), 2);
    expect("matched device still counted", oom_check(1, LIMIT * 2), 1);
    expect("matched device count", refusals(3), 2);
    unsetenv("CUDA_VISIBLE_DEVICES");

    count_memory_refusal(-1);
    count_memory_refusal(CUDA_DEVICE_MAX_COUNT);
    expect("invalid devices ignored", refusals(2) + refusals(3), 5);

    munmap((void *)file_view, sizeof(shared_region_t));
    close(cache_fd);
    unlink(cache_path);
    if (failures != 0) {
        fprintf(stderr, "%d refusal counter assertion(s) failed\n", failures);
        return 1;
    }
    puts("memory limit refusal tests passed");
    return 0;
}
