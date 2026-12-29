/*
 * Copyright 2026 Project-HAMi Authors.
 *
 * GPU-free regression test for NULL pointer handling in cuLaunchKernelEx(),
 * cuMemCreate(), cuMemAddressReserve() and cuMemPoolGetAttribute().
 *
 * These hooks must forward calls with NULL arguments directly to the
 * underlying CUDA driver without dereferencing those pointers or invoking
 * accounting/rate-limiting paths, while leaving normal non-NULL calls intact.
 */
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "allocator/allocator.h"
#include "include/libcuda_hook.h"
#include "multiprocess/multiprocess_memory_limit.h"

cuda_entry_t cuda_library_entry[CUDA_ENTRY_END];

/* memory.c routes launches through event.c's first-use accounting (#442). */
CUresult module_kernel_first_use(const void *kernel, CUstream stream,
                                 CUresult (*call)(void *), void *arg) {
    (void)kernel;
    (void)stream;
    return call(arg);
}

/* Its launch-time stack reservation is tested in test_module_accounting. */
CUresult launch_reserve_local_memory(CUfunction f, CUstream stream, const launch_geometry_t *geo,
                                     launch_stack_raise_t *raise) {
    (void)f;
    (void)stream;
    (void)geo;
    if (raise != NULL) {
        raise->raised = 0;
    }
    return CUDA_SUCCESS;
}

CUresult launch_finish_local_memory(const launch_stack_raise_t *raise, CUresult res) {
    (void)raise;
    return res;
}

int pidfound = 1;

static int failures;
static int g_pre_launch_calls;
static int g_rate_limiter_calls;
static int64_t g_last_grid;
static int64_t g_last_block;
static int g_launch_driver_calls;
static const CUlaunchConfig *g_last_launch_config;
static CUresult g_launch_driver_result = CUDA_SUCCESS;

static int g_reserve_calls;
static int g_release_calls;
static int g_add_chunk_calls;
static int g_vmm_created_calls;
static int g_mem_create_driver_calls;
static CUmemGenericAllocationHandle *g_last_create_handle;
static const CUmemAllocationProp *g_last_create_prop;
static CUresult g_mem_create_driver_result = CUDA_SUCCESS;

void ensure_initialized(void) {}
void ensure_hostpid(void) {}
void memory_op_enter(void) {}
void memory_op_leave(void) {}
int is_gpu_core_limit_enabled(void) { return 0; }
int wait_status_self(int status) { return status == 1; }

void pre_launch_kernel(void) {
    g_pre_launch_calls++;
}

void rate_limiter(int64_t grids, int64_t blocks, CUstream stream) {
    (void)stream;
    g_rate_limiter_calls++;
    g_last_grid = grids;
    g_last_block = blocks;
}

CUresult graph_capture_info(CUstream stream, CUstreamCaptureStatus *status,
                            cuuint64_t *id, CUgraph *graph) {
    (void)stream;
    if (status != NULL) {
        *status = CU_STREAM_CAPTURE_STATUS_NONE;
    }
    if (id != NULL) {
        *id = 0;
    }
    if (graph != NULL) {
        *graph = NULL;
    }
    return CUDA_SUCCESS;
}

CUresult cuCtxGetDevice(CUdevice *device) {
    *device = 0;
    return CUDA_SUCCESS;
}

int reserve_device_memory(CUdevice dev, size_t size) {
    if (dev < 0 || size == 0) {
        return -1;
    }
    g_reserve_calls++;
    return 0;
}

void release_device_memory(CUdevice dev, size_t size) {
    if (dev >= 0 && size > 0) {
        g_release_calls++;
    }
}

int add_chunk_only(CUdeviceptr address, size_t size, CUdevice dev) {
    if (address == 0 || size == 0 || dev < 0) {
        return -1;
    }
    g_add_chunk_calls++;
    return 0;
}

int add_context_chunk_only(CUdeviceptr address, size_t size, CUdevice dev) {
    return add_chunk_only(address, size, dev);
}

int remove_chunk_only(CUdeviceptr address) {
    return address == 0 ? -1 : 0;
}

struct vmm_handle_entry { CUdevice dev; size_t bytes; };

vmm_handle_entry *vmm_create_begin(size_t bytes, CUdevice dev) {
    static vmm_handle_entry entry;
    entry.dev = dev;
    entry.bytes = bytes;
    return &entry;
}

void vmm_create_end(vmm_handle_entry *pending, const CUmemGenericAllocationHandle *handle) {
    if (handle != NULL && *handle != 0 && pending->bytes == 4096 && pending->dev >= 0)
        g_vmm_created_calls++;
}

static CUresult stub_cuLaunchKernelEx(const CUlaunchConfig *config,
                                      CUfunction f, void **kernelParams,
                                      void **extra) {
    (void)f;
    (void)kernelParams;
    (void)extra;
    g_launch_driver_calls++;
    g_last_launch_config = config;
    return g_launch_driver_result;
}

static CUresult stub_cuMemCreate(CUmemGenericAllocationHandle *handle,
                                 size_t size, const CUmemAllocationProp *prop,
                                 cuuint64_t flags) {
    g_mem_create_driver_calls++;
    g_last_create_handle = handle;
    g_last_create_prop = prop;
    if (g_mem_create_driver_result == CUDA_SUCCESS && handle != NULL &&
        size > 0 && flags == 0) {
        *handle = 0x1234ULL;
    }
    return g_mem_create_driver_result;
}

static CUresult stub_cuMemAddressReserve(CUdeviceptr *ptr, size_t size,
                                         size_t alignment, CUdeviceptr addr,
                                         cuuint64_t flags) {
    (void)size;
    (void)addr;
    (void)flags;
    if (ptr == NULL || alignment == 3) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *ptr = 0x400000;
    return CUDA_SUCCESS;
}

static CUresult stub_cuMemPoolGetAttribute(CUmemoryPool pool,
                                           CUmemPool_attribute attr,
                                           void *value) {
    if (pool == NULL || value == NULL) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    switch (attr) {
#if CUDA_VERSION >= 13020
        case CU_MEMPOOL_ATTR_LOCATION_ID: {
            int id = 2;
            memcpy(value, &id, sizeof(id));
            return CUDA_SUCCESS;
        }
        case CU_MEMPOOL_ATTR_LOCATION_TYPE: {
            CUmemLocationType type = CU_MEM_LOCATION_TYPE_DEVICE;
            memcpy(value, &type, sizeof(type));
            return CUDA_SUCCESS;
        }
#endif
        case CU_MEMPOOL_ATTR_REUSE_FOLLOW_EVENT_DEPENDENCIES:
        case CU_MEMPOOL_ATTR_REUSE_ALLOW_OPPORTUNISTIC:
        case CU_MEMPOOL_ATTR_REUSE_ALLOW_INTERNAL_DEPENDENCIES: {
            int enabled = 1;
            memcpy(value, &enabled, sizeof(enabled));
            return CUDA_SUCCESS;
        }
#if CUDA_VERSION >= 11030
        case CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH:
#endif
        case CU_MEMPOOL_ATTR_RELEASE_THRESHOLD: {
            uint64_t threshold = 65536;
            memcpy(value, &threshold, sizeof(threshold));
            return CUDA_SUCCESS;
        }
        default: {
            unsigned char byte = 0x5a;
            memcpy(value, &byte, sizeof(byte));
            return CUDA_SUCCESS;
        }
    }
}

static void check_eq(const char *what, int64_t got, int64_t want) {
    if (got != want) {
        fprintf(stderr, "FAIL %s: got %" PRId64 ", expected %" PRId64 "\n",
                what, got, want);
        failures++;
    }
}

static void reset_counters(void) {
    g_pre_launch_calls = 0;
    g_rate_limiter_calls = 0;
    g_last_grid = 0;
    g_last_block = 0;
    g_launch_driver_calls = 0;
    g_last_launch_config = NULL;
    g_reserve_calls = 0;
    g_release_calls = 0;
    g_add_chunk_calls = 0;
    g_vmm_created_calls = 0;
    g_mem_create_driver_calls = 0;
    g_last_create_handle = NULL;
    g_last_create_prop = NULL;
}

int main(void) {
    CUlaunchConfig cfg = {0};
    CUmemAllocationProp prop = {0};
    CUmemGenericAllocationHandle handle = 0;
    CUresult res;

    log_utils_init();
    cuda_library_entry[OVERRIDE_cuLaunchKernelEx].fn_ptr = stub_cuLaunchKernelEx;
    cuda_library_entry[OVERRIDE_cuMemCreate].fn_ptr = stub_cuMemCreate;

    /* 1. cuLaunchKernelEx(NULL, ...) forwards to driver without crashing. */
    reset_counters();
    g_launch_driver_result = CUDA_ERROR_INVALID_VALUE;
    res = cuLaunchKernelEx(NULL, NULL, NULL, NULL);
    check_eq("cuLaunchKernelEx(NULL) status", res, CUDA_ERROR_INVALID_VALUE);
    check_eq("cuLaunchKernelEx(NULL) driver calls", g_launch_driver_calls, 1);
    check_eq("cuLaunchKernelEx(NULL) pre_launch calls", g_pre_launch_calls, 0);
    check_eq("cuLaunchKernelEx(NULL) rate_limiter calls", g_rate_limiter_calls, 0);

    /* 2. cuLaunchKernelEx(NULL, ...) returns NOT_SUPPORTED if entry missing. */
    reset_counters();
    cuda_library_entry[OVERRIDE_cuLaunchKernelEx].fn_ptr = NULL;
    res = cuLaunchKernelEx(NULL, NULL, NULL, NULL);
    check_eq("cuLaunchKernelEx(NULL, missing) status", res,
             CUDA_ERROR_NOT_SUPPORTED);
    cuda_library_entry[OVERRIDE_cuLaunchKernelEx].fn_ptr = stub_cuLaunchKernelEx;

    /* 3. cuLaunchKernelEx with valid config preserves rate limiting. */
    reset_counters();
    g_launch_driver_result = CUDA_SUCCESS;
    cfg.gridDimX = 2;
    cfg.gridDimY = 3;
    cfg.gridDimZ = 4;
    cfg.blockDimX = 5;
    cfg.blockDimY = 6;
    cfg.blockDimZ = 1;
    res = cuLaunchKernelEx(&cfg, NULL, NULL, NULL);
    check_eq("cuLaunchKernelEx(valid) status", res, CUDA_SUCCESS);
    check_eq("cuLaunchKernelEx(valid) pre_launch calls", g_pre_launch_calls, 1);
    check_eq("cuLaunchKernelEx(valid) rate_limiter calls", g_rate_limiter_calls, 1);
    check_eq("cuLaunchKernelEx(valid) grid", g_last_grid, 24);
    check_eq("cuLaunchKernelEx(valid) block", g_last_block, 30);
    check_eq("cuLaunchKernelEx(valid) driver calls", g_launch_driver_calls, 1);
    if (g_last_launch_config != &cfg) {
        fprintf(stderr, "FAIL cuLaunchKernelEx(valid): config pointer mismatch\n");
        failures++;
    }

    /* 4. cuMemCreate with NULL prop forwards to driver without crashing. */
    reset_counters();
    g_mem_create_driver_result = CUDA_ERROR_INVALID_VALUE;
    res = cuMemCreate(&handle, 4096, NULL, 0);
    check_eq("cuMemCreate(NULL prop) status", res, CUDA_ERROR_INVALID_VALUE);
    check_eq("cuMemCreate(NULL prop) driver calls", g_mem_create_driver_calls, 1);
    check_eq("cuMemCreate(NULL prop) reserve calls", g_reserve_calls, 0);
    check_eq("cuMemCreate(NULL prop) add_chunk calls", g_add_chunk_calls, 0);
    if (g_last_create_prop != NULL) {
        fprintf(stderr, "FAIL cuMemCreate(NULL prop): expected NULL prop\n");
        failures++;
    }

    /* 5. cuMemCreate with NULL handle forwards without dereferencing handle. */
    reset_counters();
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;
    g_mem_create_driver_result = CUDA_ERROR_INVALID_VALUE;
    res = cuMemCreate(NULL, 4096, &prop, 0);
    check_eq("cuMemCreate(NULL handle) status", res, CUDA_ERROR_INVALID_VALUE);
    check_eq("cuMemCreate(NULL handle) driver calls", g_mem_create_driver_calls, 1);
    check_eq("cuMemCreate(NULL handle) reserve calls", g_reserve_calls, 0);
    check_eq("cuMemCreate(NULL handle) add_chunk calls", g_add_chunk_calls, 0);
    if (g_last_create_handle != NULL) {
        fprintf(stderr, "FAIL cuMemCreate(NULL handle): expected NULL handle\n");
        failures++;
    }

    /* 6. cuMemCreate with NULL prop returns NOT_SUPPORTED if entry missing. */
    reset_counters();
    cuda_library_entry[OVERRIDE_cuMemCreate].fn_ptr = NULL;
    res = cuMemCreate(&handle, 4096, NULL, 0);
    check_eq("cuMemCreate(NULL, missing) status", res, CUDA_ERROR_NOT_SUPPORTED);
    cuda_library_entry[OVERRIDE_cuMemCreate].fn_ptr = stub_cuMemCreate;

    /* 7. cuMemCreate with valid handle and prop preserves accounting. */
    reset_counters();
    handle = 0;
    g_mem_create_driver_result = CUDA_SUCCESS;
    res = cuMemCreate(&handle, 4096, &prop, 0);
    check_eq("cuMemCreate(valid) status", res, CUDA_SUCCESS);
    if (handle != 0x1234ULL) {
        fprintf(stderr, "FAIL cuMemCreate(valid): unexpected handle\n");
        failures++;
    }
    check_eq("cuMemCreate(valid) reserve calls", g_reserve_calls, 1);
    check_eq("cuMemCreate(valid) driver calls", g_mem_create_driver_calls, 1);
    check_eq("cuMemCreate(valid) add_chunk calls", g_add_chunk_calls, 0);
    check_eq("cuMemCreate(valid) vmm_created calls", g_vmm_created_calls, 1);

    /* 8. INFO logging must only read the output of a successful reservation. */
    g_log_level = 3;
    cuda_library_entry[OVERRIDE_cuMemAddressReserve].fn_ptr = stub_cuMemAddressReserve;
    CUdeviceptr address = 0x12345678;  /* CTest rejects this stale value in the log. */
    res = cuMemAddressReserve(&address, 4096, 3, 0, 0);
    check_eq("cuMemAddressReserve(invalid alignment)", res, CUDA_ERROR_INVALID_VALUE);
    res = cuMemAddressReserve(NULL, 4096, 0, 0, 0);
    check_eq("cuMemAddressReserve(NULL)", res, CUDA_ERROR_INVALID_VALUE);
    res = cuMemAddressReserve(&address, 4096, 0, 0, 0);
    check_eq("cuMemAddressReserve(valid)", res, CUDA_SUCCESS);
    check_eq("cuMemAddressReserve(valid) address", address, 0x400000);

    /* 9. A missing cuMemAdvise_v2 or cuMemPrefetchAsync_v2 entry reports
     * NOT_SUPPORTED instead of calling a NULL pointer. */
    CUmemLocation location = {0};
    res = cuMemAdvise_v2(0x1000, 4096, CU_MEM_ADVISE_SET_READ_MOSTLY, location);
    check_eq("cuMemAdvise_v2(missing) status", res, CUDA_ERROR_NOT_SUPPORTED);
    res = cuMemPrefetchAsync_v2(0x1000, 4096, location, 0, NULL);
    check_eq("cuMemPrefetchAsync_v2(missing) status", res, CUDA_ERROR_NOT_SUPPORTED);

    /* 10. cuMemPoolGetAttribute INFO logging must not dereference value on
     * error or read past a smaller attribute's buffer (e.g. 4-byte int). */
    g_log_level = 3;
    cuda_library_entry[OVERRIDE_cuMemPoolGetAttribute].fn_ptr =
        stub_cuMemPoolGetAttribute;
    CUmemoryPool fake_pool = (CUmemoryPool)(uintptr_t)1;
    res = cuMemPoolGetAttribute(fake_pool, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, NULL);
    check_eq("cuMemPoolGetAttribute(NULL value)", res, CUDA_ERROR_INVALID_VALUE);
    uint64_t stale_attr = 9876543210ULL;  /* CTest rejects this stale value in the log. */
    res = cuMemPoolGetAttribute(NULL, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &stale_attr);
    check_eq("cuMemPoolGetAttribute(NULL pool)", res, CUDA_ERROR_INVALID_VALUE);

    int64_t page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
        fprintf(stderr, "FAIL sysconf(_SC_PAGESIZE) returned %" PRId64 "\n", page_size);
        failures++;
    } else {
        size_t page_bytes = (size_t)page_size;
        void *mapping = mmap(NULL, page_bytes * 2, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mapping == MAP_FAILED) {
            fprintf(stderr, "FAIL mmap for guard page failed\n");
            failures++;
        } else {
            if (mprotect((char *)mapping + page_bytes, page_bytes, PROT_NONE) != 0) {
                fprintf(stderr, "FAIL mprotect for guard page failed\n");
                failures++;
            } else {
                char *page_end = (char *)mapping + page_bytes;

                /* 4-byte int attribute right before the PROT_NONE guard page:
                 * an 8-byte *(long *) read would SIGSEGV here. */
                void *int_slot = page_end - sizeof(int);
                int int_val = 0;
                res = cuMemPoolGetAttribute(
                    fake_pool, CU_MEMPOOL_ATTR_REUSE_ALLOW_OPPORTUNISTIC, int_slot);
                check_eq("cuMemPoolGetAttribute(int attr)", res, CUDA_SUCCESS);
                memcpy(&int_val, int_slot, sizeof(int_val));
                check_eq("cuMemPoolGetAttribute(int attr) value", int_val, 1);

#if CUDA_VERSION >= 13020
                res = cuMemPoolGetAttribute(
                    fake_pool, CU_MEMPOOL_ATTR_LOCATION_ID, int_slot);
                check_eq("cuMemPoolGetAttribute(location id)", res, CUDA_SUCCESS);
                memcpy(&int_val, int_slot, sizeof(int_val));
                check_eq("cuMemPoolGetAttribute(location id) value", int_val, 2);

                void *loc_slot = page_end - sizeof(CUmemLocationType);
                CUmemLocationType loc_val = CU_MEM_LOCATION_TYPE_INVALID;
                res = cuMemPoolGetAttribute(
                    fake_pool, CU_MEMPOOL_ATTR_LOCATION_TYPE, loc_slot);
                check_eq("cuMemPoolGetAttribute(location type)", res, CUDA_SUCCESS);
                memcpy(&loc_val, loc_slot, sizeof(loc_val));
                check_eq("cuMemPoolGetAttribute(location type) value",
                         (int64_t)loc_val, (int64_t)CU_MEM_LOCATION_TYPE_DEVICE);
#endif

                void *u64_slot = page_end - sizeof(uint64_t);
                uint64_t u64_val = 0;
                res = cuMemPoolGetAttribute(
                    fake_pool, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, u64_slot);
                check_eq("cuMemPoolGetAttribute(u64 attr)", res, CUDA_SUCCESS);
                memcpy(&u64_val, u64_slot, sizeof(u64_val));
                check_eq("cuMemPoolGetAttribute(u64 attr) value", (int64_t)u64_val, 65536);

                /* Unknown/future attribute with a 1-byte buffer before the guard page:
                 * default logging must not dereference value. */
                void *byte_slot = page_end - 1;
                unsigned char byte_val = 0;
                res = cuMemPoolGetAttribute(
                    fake_pool, (CUmemPool_attribute)999, byte_slot);
                check_eq("cuMemPoolGetAttribute(unknown attr)", res, CUDA_SUCCESS);
                memcpy(&byte_val, byte_slot, sizeof(byte_val));
                check_eq("cuMemPoolGetAttribute(unknown attr) value", byte_val, 0x5a);
            }
            munmap(mapping, page_bytes * 2);
        }
    }

    if (failures != 0) {
        fprintf(stderr, "%d cuda null-args assertion(s) failed\n", failures);
        return 1;
    }
    puts("cuda null-args tests passed");
    return 0;
}
