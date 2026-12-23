/*
 * Copyright 2026 Project-HAMi Authors.
 *
 * GPU-free regression test: pinned host memory from cuMemAllocHost_v2,
 * cuMemHostAlloc and cuMemHostRegister_v2 lives in host RAM and is not
 * charged to the device memory limit, so these calls must succeed even when
 * the device is already over its limit. That happens without any bug: the
 * context charge is taken without a quota check, so a second process
 * starting in a full pod pushes it over. The device allocations must still
 * be refused in that state.
 */
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "allocator/allocator.h"
#include "include/libcuda_hook.h"
#include "multiprocess/multiprocess_memory_limit.h"

#define MIB (1024ULL * 1024ULL)

cuda_entry_t cuda_library_entry[CUDA_ENTRY_END];
int pidfound = 1;

int check_oom(void);

static int failures;
static size_t g_usage[CUDA_DEVICE_MAX_COUNT];
static uint64_t g_limit[CUDA_DEVICE_MAX_COUNT];

static int g_host_alloc_calls;
static int g_host_free_calls;
static int g_host_register_calls;
static int g_host_unregister_calls;
static int g_device_alloc_calls;
static char g_host_buffer[64];

static void check_eq(const char *what, int64_t got, int64_t want) {
    if (got != want) {
        fprintf(stderr, "FAIL %s: got %" PRId64 ", expected %" PRId64 "\n",
                what, got, want);
        failures++;
    }
}

void ensure_initialized(void) {}
void ensure_hostpid(void) {}
void lock_shrreg(void) {}
void unlock_shrreg(void) {}
int is_gpu_core_limit_enabled(void) { return 0; }
int wait_status_self(int status) { return status == 1; }
int clear_proc_slot_nolock(int force) {
    (void)force;
    return 0;
}

void count_memory_refusal(int cudadev) { (void)cudadev; }

unsigned int cuda_to_nvml_map(unsigned int dev) {
    if (dev >= CUDA_DEVICE_MAX_COUNT) {
        return CUDA_DEVICE_MAX_COUNT;
    }
    return dev;
}

uint64_t get_current_device_memory_limit(const int dev) {
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        failures++;
        return 0;
    }
    return g_limit[dev];
}

size_t get_gpu_memory_usage(const int dev) {
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        failures++;
        return 0;
    }
    return g_usage[dev];
}

int add_gpu_device_memory_usage(int32_t pid, int dev, size_t usage, int type) {
    (void)pid;
    (void)type;
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        failures++;
        return -1;
    }
    g_usage[dev] += usage;
    return 0;
}

int rm_gpu_device_memory_usage(int32_t pid, int dev, size_t usage, int type) {
    (void)pid;
    (void)type;
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT || g_usage[dev] < usage) {
        failures++;
        return -1;
    }
    g_usage[dev] -= usage;
    return 0;
}

CUresult cuCtxGetDevice(CUdevice *device) {
    *device = 0;
    return CUDA_SUCCESS;
}

static CUresult stub_cuMemAllocHost_v2(void **hptr, size_t bytesize) {
    (void)bytesize;
    g_host_alloc_calls++;
    *hptr = g_host_buffer;
    return CUDA_SUCCESS;
}

static CUresult stub_cuMemHostAlloc(void **hptr, size_t bytesize, unsigned int flags) {
    (void)bytesize;
    (void)flags;
    g_host_alloc_calls++;
    *hptr = g_host_buffer;
    return CUDA_SUCCESS;
}

static CUresult stub_cuMemFreeHost(void *hptr) {
    (void)hptr;
    g_host_free_calls++;
    return CUDA_SUCCESS;
}

static CUresult stub_cuMemHostRegister_v2(void *hptr, size_t bytesize, unsigned int flags) {
    (void)hptr;
    (void)bytesize;
    (void)flags;
    g_host_register_calls++;
    return CUDA_SUCCESS;
}

static CUresult stub_cuMemHostUnregister(void *hptr) {
    (void)hptr;
    g_host_unregister_calls++;
    return CUDA_SUCCESS;
}

static CUresult stub_cuMemAllocManaged(CUdeviceptr *dptr, size_t bytesize, unsigned int flags) {
    (void)bytesize;
    (void)flags;
    g_device_alloc_calls++;
    *dptr = 0x1000;
    return CUDA_SUCCESS;
}

int main(void) {
    allocated_list list = {0};
    void *hptr = NULL;
    CUdeviceptr dptr = 0;
    CUresult res;

    log_utils_init();
    device_overallocated = &list;
    cuda_library_entry[OVERRIDE_cuMemAllocHost_v2].fn_ptr = stub_cuMemAllocHost_v2;
    cuda_library_entry[OVERRIDE_cuMemHostAlloc].fn_ptr = stub_cuMemHostAlloc;
    cuda_library_entry[OVERRIDE_cuMemFreeHost].fn_ptr = stub_cuMemFreeHost;
    cuda_library_entry[OVERRIDE_cuMemHostRegister_v2].fn_ptr = stub_cuMemHostRegister_v2;
    cuda_library_entry[OVERRIDE_cuMemHostUnregister].fn_ptr = stub_cuMemHostUnregister;
    cuda_library_entry[OVERRIDE_cuMemAllocManaged].fn_ptr = stub_cuMemAllocManaged;

    /* 1 GiB limit, 1.25 GiB charged: over the limit. */
    g_limit[0] = 1024 * MIB;
    g_usage[0] = 1280 * MIB;
    check_eq("device is over its limit", check_oom() != 0, 1);

    res = cuMemAllocHost_v2(&hptr, 64 * MIB);
    check_eq("cuMemAllocHost_v2 status", res, CUDA_SUCCESS);
    check_eq("cuMemAllocHost_v2 keeps the buffer", hptr == g_host_buffer, 1);

    hptr = NULL;
    res = cuMemHostAlloc(&hptr, 64 * MIB, CU_MEMHOSTALLOC_DEVICEMAP);
    check_eq("cuMemHostAlloc status", res, CUDA_SUCCESS);
    check_eq("cuMemHostAlloc keeps the buffer", hptr == g_host_buffer, 1);

    res = cuMemHostRegister_v2(g_host_buffer, sizeof(g_host_buffer), 0);
    check_eq("cuMemHostRegister_v2 status", res, CUDA_SUCCESS);

    check_eq("driver host allocations", g_host_alloc_calls, 2);
    check_eq("driver host registrations", g_host_register_calls, 1);
    check_eq("host buffers freed by the hook", g_host_free_calls, 0);
    check_eq("host buffers unregistered by the hook", g_host_unregister_calls, 0);
    check_eq("pinned host memory charges nothing", (int64_t)g_usage[0], (int64_t)(1280 * MIB));

    /* Device memory is still refused in the same state. */
    res = cuMemAllocManaged(&dptr, 64 * MIB, CU_MEM_ATTACH_GLOBAL);
    check_eq("cuMemAllocManaged over the limit", res, CUDA_ERROR_OUT_OF_MEMORY);
    check_eq("cuMemAllocManaged reaches the driver", g_device_alloc_calls, 0);

    device_overallocated = NULL;
    if (failures != 0) {
        fprintf(stderr, "%d pinned host memory assertion(s) failed\n", failures);
        return 1;
    }
    puts("pinned host memory over-limit tests passed");
    return 0;
}
