/*
 * Copyright 2026 Project-HAMi Authors.
 *
 * GPU-free regression test for cuMemCreate() target device attribution.
 *
 * cuMemCreate() allocates physical memory on prop->location.id regardless of
 * the calling thread's current CUDA context device. Quota checks, reservations,
 * chunk tracking, failure rollbacks, and cuMemRelease() refunds must all target
 * prop->location.id, while out-of-range ordinals (including -1) and non-device
 * locations bypass device accounting and preserve native driver validation.
 */
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/epoll.h>
#include <unistd.h>

#include "allocator/allocator.h"
#include "include/libcuda_hook.h"
#include "multiprocess/multiprocess_memory_limit.h"

#define MIB (1024ULL * 1024ULL)

cuda_entry_t cuda_library_entry[CUDA_ENTRY_END];
int pidfound = 1;

static int failures;
static size_t g_usage[CUDA_DEVICE_MAX_COUNT];
static uint64_t g_limit[CUDA_DEVICE_MAX_COUNT];
static CUdevice g_ctx_device;
static CUresult g_ctx_result = CUDA_SUCCESS;
static int g_ctx_get_device_calls;

static int g_device_count = 3;
static CUresult g_device_count_result = CUDA_SUCCESS;

static int g_add_calls;
static int g_rm_calls;
static int g_last_add_dev = -1;
static int g_last_rm_dev = -1;

static int g_driver_create_calls;
static int g_driver_release_calls;
static CUresult g_driver_create_result = CUDA_SUCCESS;
static CUmemGenericAllocationHandle g_next_handle = 0x1000ULL;

/* Fail one of the two host allocations used to track a new VMM handle. */
static int fail_allocation;
void *__real_calloc(size_t count, size_t size);
void *__real_malloc(size_t size);

void *__wrap_calloc(size_t count, size_t size) {
    if (fail_allocation > 0 && --fail_allocation == 0) return NULL;
    return __real_calloc(count, size);
}

void *__wrap_malloc(size_t size) {
    if (fail_allocation > 0 && --fail_allocation == 0) return NULL;
    return __real_malloc(size);
}

static void check_eq(const char *what, int64_t got, int64_t want) {
    if (got != want) {
        fprintf(stderr, "FAIL %s: got %" PRId64 ", expected %" PRId64 "\n",
                what, got, want);
        failures++;
    }
}

static void check_u64(const char *what, uint64_t got, uint64_t want) {
    if (got != want) {
        fprintf(stderr, "FAIL %s: got %" PRIu64 ", expected %" PRIu64 "\n",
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
void count_memory_refusal(int cudadev) {
    (void)cudadev;
}

unsigned int cuda_to_nvml_map(unsigned int dev) {
    if (dev >= CUDA_DEVICE_MAX_COUNT) {
        return CUDA_DEVICE_MAX_COUNT;
    }
    return dev;
}

uint64_t get_current_device_memory_limit(const int dev) {
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        fprintf(stderr, "FAIL get_current_device_memory_limit: OOB dev=%d\n", dev);
        failures++;
        return 0;
    }
    return g_limit[dev];
}

size_t get_gpu_memory_usage(const int dev) {
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        fprintf(stderr, "FAIL get_gpu_memory_usage: OOB dev=%d\n", dev);
        failures++;
        return 0;
    }
    return g_usage[dev];
}

int add_gpu_device_memory_usage(int32_t pid, int dev, size_t usage, int type) {
    check_eq("add_gpu_device_memory_usage pid", pid, getpid());
    check_eq("add_gpu_device_memory_usage type", type, 2);
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        fprintf(stderr, "FAIL add_gpu_device_memory_usage: OOB dev=%d\n", dev);
        failures++;
        return -1;
    }
    g_usage[dev] += usage;
    g_add_calls++;
    g_last_add_dev = dev;
    return 0;
}

int rm_gpu_device_memory_usage(int32_t pid, int dev, size_t usage, int type) {
    check_eq("rm_gpu_device_memory_usage pid", pid, getpid());
    check_eq("rm_gpu_device_memory_usage type", type, 2);
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        fprintf(stderr, "FAIL rm_gpu_device_memory_usage: OOB dev=%d\n", dev);
        failures++;
        return -1;
    }
    if (g_usage[dev] < usage) {
        fprintf(stderr, "FAIL rm_gpu_device_memory_usage: underflow on dev=%d\n",
                dev);
        failures++;
        g_usage[dev] = 0;
    } else {
        g_usage[dev] -= usage;
    }
    g_rm_calls++;
    g_last_rm_dev = dev;
    return 0;
}

CUresult cuCtxGetDevice(CUdevice *device) {
    g_ctx_get_device_calls++;
    if (g_ctx_result == CUDA_SUCCESS && device != NULL) {
        *device = g_ctx_device;
    }
    return g_ctx_result;
}

static CUresult stub_cuDeviceGetCount(int *count) {
    if (g_device_count_result != CUDA_SUCCESS) {
        return g_device_count_result;
    }
    *count = g_device_count;
    return CUDA_SUCCESS;
}

static CUresult stub_cuMemCreate(CUmemGenericAllocationHandle *handle,
                                 size_t size, const CUmemAllocationProp *prop,
                                 cuuint64_t flags) {
    (void)size;
    (void)flags;
    g_driver_create_calls++;
    if (prop == NULL || handle == NULL) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (prop->location.type == CU_MEM_LOCATION_TYPE_DEVICE &&
        (prop->location.id < 0 || prop->location.id >= g_device_count)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (g_driver_create_result == CUDA_SUCCESS) {
        *handle = ++g_next_handle;
    }
    return g_driver_create_result;
}

static CUresult stub_cuMemRelease(CUmemGenericAllocationHandle handle) {
    (void)handle;
    g_driver_release_calls++;
    return CUDA_SUCCESS;
}

static void reset_state(void) {
    memset(g_usage, 0, sizeof(g_usage));
    memset(g_limit, 0, sizeof(g_limit));
    g_ctx_device = 0;
    g_ctx_result = CUDA_SUCCESS;
    g_ctx_get_device_calls = 0;
    g_device_count = 3;
    g_device_count_result = CUDA_SUCCESS;
    g_add_calls = 0;
    g_rm_calls = 0;
    g_last_add_dev = -1;
    g_last_rm_dev = -1;
    g_driver_create_calls = 0;
    g_driver_release_calls = 0;
    g_driver_create_result = CUDA_SUCCESS;
}

static void test_cross_device_charge_and_release(void) {
    CUmemAllocationProp prop = {0};
    CUmemGenericAllocationHandle handle = 0;
    CUresult res;

    reset_state();
    g_ctx_device = 0;
    g_limit[0] = 100 * MIB;
    g_usage[0] = 90 * MIB;
    g_limit[1] = 100 * MIB;
    g_usage[1] = 0;

    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 1;

    res = cuMemCreate(&handle, 50 * MIB, &prop, 0);
    check_eq("cross-device create status", res, CUDA_SUCCESS);
    check_eq("cross-device create driver calls", g_driver_create_calls, 1);
    check_eq("cross-device create cuCtxGetDevice calls", g_ctx_get_device_calls, 0);
    check_eq("cross-device create charged dev", g_last_add_dev, 1);
    check_u64("cross-device create dev0 usage", g_usage[0], 90 * MIB);
    check_u64("cross-device create dev1 usage", g_usage[1], 50 * MIB);

    if (res == CUDA_SUCCESS) {
        res = cuMemRelease(handle);
        check_eq("cross-device release status", res, CUDA_SUCCESS);
        check_eq("cross-device release driver calls", g_driver_release_calls, 1);
        check_eq("cross-device release refunded dev", g_last_rm_dev, 1);
        check_u64("cross-device release dev0 usage", g_usage[0], 90 * MIB);
        check_u64("cross-device release dev1 usage", g_usage[1], 0);
    }
}

static void test_cross_device_quota_enforced(void) {
    CUmemAllocationProp prop = {0};
    CUmemGenericAllocationHandle handle = 0;
    CUresult res;

    reset_state();
    g_ctx_device = 0;
    g_limit[0] = 100 * MIB;
    g_usage[0] = 0;
    g_limit[1] = 100 * MIB;
    g_usage[1] = 80 * MIB;

    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 1;

    res = cuMemCreate(&handle, 50 * MIB, &prop, 0);
    check_eq("cross-device oom status", res, CUDA_ERROR_OUT_OF_MEMORY);
    check_eq("cross-device oom driver calls", g_driver_create_calls, 0);
    check_eq("cross-device oom add calls", g_add_calls, 0);
    check_u64("cross-device oom dev0 usage", g_usage[0], 0);
    check_u64("cross-device oom dev1 usage", g_usage[1], 80 * MIB);
}

static void test_tracking_failure_precedes_create(void) {
    CUmemAllocationProp prop = {0};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 1;

    for (int allocation = 1; allocation <= 2; allocation++) {
        reset_state();
        g_usage[1] = 10 * MIB;
        g_limit[1] = 100 * MIB;
        CUmemGenericAllocationHandle handle = 0x1234;
        fail_allocation = allocation;
        CUresult res = cuMemCreate(&handle, 50 * MIB, &prop, 0);
        fail_allocation = 0;

        check_eq("tracking failure status", res, CUDA_ERROR_OUT_OF_MEMORY);
        check_u64("tracking failure preserves handle", handle, 0x1234);
        check_eq("tracking failure creates", g_driver_create_calls, 0);
        check_eq("tracking failure releases", g_driver_release_calls, 0);
        check_eq("tracking failure reservations", g_add_calls, 1);
        check_eq("tracking failure refunds", g_rm_calls, 1);
        check_eq("tracking failure refund device", g_last_rm_dev, 1);
        check_u64("tracking failure usage", g_usage[1], 10 * MIB);
    }
}

static void test_driver_failure_refunds_location_device(void) {
    CUmemAllocationProp prop = {0};
    CUmemGenericAllocationHandle handle = 0;
    CUresult res;

    reset_state();
    g_ctx_device = 0;
    g_limit[0] = 100 * MIB;
    g_usage[0] = 20 * MIB;
    g_limit[1] = 100 * MIB;
    g_usage[1] = 10 * MIB;
    g_driver_create_result = CUDA_ERROR_INVALID_VALUE;

    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 1;

    res = cuMemCreate(&handle, 50 * MIB, &prop, 0);
    check_eq("driver-fail status", res, CUDA_ERROR_INVALID_VALUE);
    check_eq("driver-fail driver calls", g_driver_create_calls, 1);
    check_eq("driver-fail release calls", g_driver_release_calls, 0);
    check_eq("driver-fail add calls", g_add_calls, 1);
    check_eq("driver-fail rm calls", g_rm_calls, 1);
    check_eq("driver-fail charged dev", g_last_add_dev, 1);
    check_eq("driver-fail refunded dev", g_last_rm_dev, 1);
    check_u64("driver-fail dev0 usage", g_usage[0], 20 * MIB);
    check_u64("driver-fail dev1 usage", g_usage[1], 10 * MIB);
}

static void test_no_current_context_uses_location_device(void) {
    CUmemAllocationProp prop = {0};
    CUmemGenericAllocationHandle handle = 0;
    CUresult res;

    reset_state();
    g_ctx_result = CUDA_ERROR_INVALID_CONTEXT;
    g_limit[2] = 100 * MIB;

    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 2;

    res = cuMemCreate(&handle, 40 * MIB, &prop, 0);
    check_eq("no-ctx create status", res, CUDA_SUCCESS);
    check_eq("no-ctx charged dev", g_last_add_dev, 2);
    check_u64("no-ctx dev2 usage", g_usage[2], 40 * MIB);

    if (res == CUDA_SUCCESS) {
        res = cuMemRelease(handle);
        check_eq("no-ctx release status", res, CUDA_SUCCESS);
        check_u64("no-ctx dev2 usage after release", g_usage[2], 0);
    }
}

static void test_invalid_location_ordinals_forwarded(void) {
    const int bad_devices[] = {
        -1, -5, 2, CUDA_DEVICE_MAX_COUNT, CUDA_DEVICE_MAX_COUNT + 1
    };
    size_t i;

    for (i = 0; i < sizeof(bad_devices) / sizeof(bad_devices[0]); i++) {
        CUmemAllocationProp prop = {0};
        CUmemGenericAllocationHandle handle = 0;
        CUresult res;

        reset_state();
        g_device_count = 2;
        g_ctx_device = 0;
        g_limit[0] = 100 * MIB;
        g_usage[0] = 100 * MIB;
        g_limit[2] = 10 * MIB;

        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = bad_devices[i];

        res = cuMemCreate(&handle, 50 * MIB, &prop, 0);
        check_eq("invalid-dev status", res, CUDA_ERROR_INVALID_VALUE);
        check_eq("invalid-dev driver calls", g_driver_create_calls, 1);
        check_eq("invalid-dev add calls", g_add_calls, 0);
        check_eq("invalid-dev rm calls", g_rm_calls, 0);
        check_eq("invalid-dev cuCtxGetDevice calls", g_ctx_get_device_calls, 0);
        check_u64("invalid-dev dev0 usage", g_usage[0], 100 * MIB);
    }
}

static void test_non_device_location_untracked(void) {
    CUmemAllocationProp prop = {0};
    CUmemGenericAllocationHandle handle = 0;
    CUresult res;

    reset_state();
    g_ctx_device = 0;
    g_limit[0] = 100 * MIB;
    g_usage[0] = 100 * MIB;

    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
#if CUDA_VERSION >= 12020
    prop.location.type = CU_MEM_LOCATION_TYPE_HOST;
#else
    prop.location.type = CU_MEM_LOCATION_TYPE_INVALID;
#endif
    prop.location.id = 0;

    res = cuMemCreate(&handle, 50 * MIB, &prop, 0);
    check_eq("non-device status", res, CUDA_SUCCESS);
    check_eq("non-device driver calls", g_driver_create_calls, 1);
    check_eq("non-device add calls", g_add_calls, 0);
    check_u64("non-device dev0 usage", g_usage[0], 100 * MIB);
}

static void test_device_count_error_propagated(void) {
    CUmemAllocationProp prop = {0};
    CUmemGenericAllocationHandle handle = 0;
    CUresult res;

    reset_state();
    g_device_count_result = CUDA_ERROR_NOT_INITIALIZED;
    g_limit[0] = 100 * MIB;

    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;

    res = cuMemCreate(&handle, 50 * MIB, &prop, 0);
    check_eq("device-count error status", res, CUDA_ERROR_NOT_INITIALIZED);
    check_eq("device-count error driver calls", g_driver_create_calls, 0);
    check_eq("device-count error add calls", g_add_calls, 0);
}

/* Use a real pollable fd so that closing and reusing its number exercises
 * the same open-file identity check as a POSIX CUDA export. */
static CUmemGenericAllocationHandle import_result;

static CUresult stub_export(void *out, CUmemGenericAllocationHandle handle,
                            CUmemAllocationHandleType type, cuuint64_t flags) {
    (void)handle;
    (void)type;
    (void)flags;
    int fd = eventfd(0, EFD_CLOEXEC);
    if (fd < 0) return CUDA_ERROR_OUT_OF_MEMORY;
    *(int *)out = fd;
    return CUDA_SUCCESS;
}

static CUresult stub_import(CUmemGenericAllocationHandle *out, void *fd, CUmemAllocationHandleType type) {
    (void)fd;
    (void)type;
    if (!import_result) return CUDA_ERROR_INVALID_VALUE;
    *out = import_result;
    return CUDA_SUCCESS;
}

static int last_tracker = -1;
int __real_epoll_create1(int flags);
int __wrap_epoll_create1(int flags) {
    last_tracker = __real_epoll_create1(flags);
    return last_tracker;
}

static void test_pending_imports(void) {
    CUmemGenericAllocationHandle a = ++g_next_handle, b = ++g_next_handle, c = ++g_next_handle;
    vmm_handle_entry *first = NULL, *second = NULL;
    int fd = eventfd(0, EFD_CLOEXEC);
    check_eq("pending export fd", fd >= 0, 1);
    if (fd < 0) return;
    reset_state();
    g_usage[1] = MIB;
    vmm_handle_entry *source = vmm_create_begin(MIB, 1);
    check_eq("create pending source", source != NULL, 1);
    if (source == NULL) {
        close(fd);
        return;
    }
    vmm_create_end(source, &a);
    vmm_handle_exported(a, fd);
    check_eq("first import begins", vmm_import_begin(fd, &first), 0);
    vmm_handle_released(a);
    check_eq("second import begins", vmm_import_begin(fd, &second), 0);
    vmm_import_end(first, b, 1);
    vmm_import_end(second, c, 1);
    vmm_handle_released(b);
    check_u64("pending-only allocation still charged", g_usage[1], MIB);

    /* Replace the tracker with another epoll instance before final release. */
    int other = __real_epoll_create1(EPOLL_CLOEXEC);
    if (other < 0 || last_tracker < 0 || dup2(other, last_tracker) < 0) {
        perror("replace epoll tracker");
        exit(1);
    }
    close(other);
    vmm_handle_released(c);
    check_u64("final pending import refunded", g_usage[1], 0);
    check_eq("replacement epoll remains open", fcntl(last_tracker, F_GETFD) >= 0, 1);
    close(last_tracker);
    close(fd);
}

static void test_import_lifetime(void) {
    CUmemAllocationProp prop = {0};
    CUmemGenericAllocationHandle a = 0, b = 0, again = 0;
    CUmemAllocationHandleType type = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    vmm_map_entry *mapping = NULL;
    int fd = -1;
    reset_state();
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 1;
    prop.requestedHandleTypes = type;
    check_eq("create", cuMemCreate(&a, 64 * MIB, &prop, 0), CUDA_SUCCESS);
    check_eq("export", cuMemExportToShareableHandle(&fd, a, type, 0), CUDA_SUCCESS);
    if (fd < 0) return;

    import_result = 0;
    check_eq("failed import", cuMemImportFromShareableHandle(&b, (void *)(intptr_t)fd, type),
             CUDA_ERROR_INVALID_VALUE);
    import_result = ++g_next_handle;
    check_eq("import", cuMemImportFromShareableHandle(&b, (void *)(intptr_t)fd, type), CUDA_SUCCESS);
    check_eq("repeat import", cuMemImportFromShareableHandle(&again, (void *)(intptr_t)fd, type), CUDA_SUCCESS);
    check_eq("one charge", g_add_calls, 1);
    check_eq("release original", cuMemRelease(a), CUDA_SUCCESS);
    check_eq("release one import", cuMemRelease(again), CUDA_SUCCESS);
    check_u64("second import held", g_usage[1], 64 * MIB);
    check_eq("begin map", vmm_map_begin(b, &mapping), 0);
    vmm_map_end(mapping, 0x10000, 1);
    check_eq("release last import", cuMemRelease(b), CUDA_SUCCESS);
    check_u64("mapped import held", g_usage[1], 64 * MIB);

    /* Replace the fd with an unrelated file while the allocation is live. */
    int other = eventfd(0, EFD_CLOEXEC);
    check_eq("replace fd", dup2(other, fd), fd);
    if (other >= 0) close(other);
    import_result = ++g_next_handle;
    check_eq("unrelated import", cuMemImportFromShareableHandle(&again, (void *)(intptr_t)fd, type), CUDA_SUCCESS);
    close(fd);
    vmm_unmapped(0x10000, 64 * MIB);
    check_u64("final unmap refunded", g_usage[1], 0);
    check_eq("untracked release", cuMemRelease(again), CUDA_SUCCESS);
    check_eq("one refund", g_rm_calls, 1);
}

int main(void) {
    allocated_list list = {0};

    log_utils_init();
    device_overallocated = &list;
    cuda_library_entry[OVERRIDE_cuDeviceGetCount].fn_ptr = stub_cuDeviceGetCount;
    cuda_library_entry[OVERRIDE_cuMemCreate].fn_ptr = stub_cuMemCreate;
    cuda_library_entry[OVERRIDE_cuMemRelease].fn_ptr = stub_cuMemRelease;

    cuda_library_entry[OVERRIDE_cuMemExportToShareableHandle].fn_ptr = stub_export;
    cuda_library_entry[OVERRIDE_cuMemImportFromShareableHandle].fn_ptr = stub_import;
    test_import_lifetime();
    test_pending_imports();
    test_cross_device_charge_and_release();
    test_cross_device_quota_enforced();
    test_tracking_failure_precedes_create();
    test_driver_failure_refunds_location_device();
    test_no_current_context_uses_location_device();
    test_invalid_location_ordinals_forwarded();
    test_non_device_location_untracked();
    test_device_count_error_propagated();

    device_overallocated = NULL;
    if (failures != 0) {
        fprintf(stderr, "%d cuMemCreate device assertion(s) failed\n", failures);
        return 1;
    }
    puts("cuMemCreate device attribution tests passed");
    return 0;
}
