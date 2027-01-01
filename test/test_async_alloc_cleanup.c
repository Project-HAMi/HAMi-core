/*
 * Copyright 2026 Project-HAMi Authors.
 *
 * GPU-free regression tests for CUDA allocation ownership and cleanup.
 *
 * 1. cuMemAllocFromPoolAsync must attribute allocations to the pool's owning
 *    device (via cuMemPoolCreate tracking, device pinned/managed pool lookup,
 *    or non-capture location attributes), and reject unknown pools.
 * 2. NULL output pointer arguments must forward directly to the driver without
 *    allocating GPU memory or dereferencing NULL.
 * 3. Async driver, pool-query, and bookkeeping-allocation failures must return valid
 *    CUresult values without leaking host list entries or GPU allocations, and
 *    must leave *dptr untouched.
 * 4. cuMemAlloc must acquire bookkeeping before calling CUDA.
 * 5. Managed allocations must keep their charge if rollback fails.
 */
#include <inttypes.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "allocator/allocator.h"
#include "include/libcuda_hook.h"
#include "multiprocess/multiprocess_memory_limit.h"

#define MIB (1024ULL * 1024ULL)
#define MAX_TRACKED_PTRS 128

cuda_entry_t cuda_library_entry[CUDA_ENTRY_END];
int pidfound = 1;

static int failures;
static size_t g_usage[CUDA_DEVICE_MAX_COUNT];
static uint64_t g_limit[CUDA_DEVICE_MAX_COUNT];
static CUdevice g_ctx_device;
static CUresult g_ctx_result = CUDA_SUCCESS;

static CUstream g_stream1;
static CUmemoryPool g_pool1;
static CUstreamCaptureStatus g_capture;
static int g_location_queries;
#if CUDA_VERSION >= 13020
static CUmemLocation g_location;
#endif
static CUmemoryPool g_default_pool0;
static CUmemoryPool g_default_pool1;
static CUmemoryPool g_created_pool0;
static CUmemoryPool g_created_host_pool;
static CUmemoryPool g_managed_def_pool0;
static CUmemoryPool g_managed_cur_pool0;
static CUmemoryPool g_host_def_pool;
static CUmemoryPool g_host_numa_pool;
static int g_device_count = 2;
static CUresult g_alloc_result = CUDA_SUCCESS;
static CUresult g_free_result = CUDA_SUCCESS;
static CUresult g_get_pool_result = CUDA_SUCCESS;
static CUresult g_pool_attr_result = CUDA_SUCCESS;
static cuuint64_t g_pool_reserved = 50 * MIB;
static int g_pool_create_calls;
static CUresult g_pool_create_result = CUDA_SUCCESS;
static size_t g_gpu1_usage_at_alloc;
static int g_alloc_calls;
static int g_pool_alloc_calls;
static int g_free_calls;
static CUdeviceptr g_last_freed;
static CUdeviceptr *g_last_dptr_arg;
static CUdeviceptr g_next_ptr = 0x4000ULL;

/* Deterministic malloc/free tracking via --wrap=malloc,--wrap=free. */
void *__real_malloc(size_t size);
void __real_free(void *ptr);

static int g_track_heap;
static int g_fail_malloc_at;
static int g_malloc_seq;
static void *g_tracked_ptrs[MAX_TRACKED_PTRS];
static int g_tracked_live;

void *__wrap_malloc(size_t size) {
    if (g_fail_malloc_at > 0) {
        g_malloc_seq++;
        if (g_malloc_seq == g_fail_malloc_at) {
            return NULL;
        }
    }
    void *p = __real_malloc(size);
    if (g_track_heap && p != NULL) {
        int i;
        for (i = 0; i < MAX_TRACKED_PTRS; i++) {
            if (g_tracked_ptrs[i] == NULL) {
                g_tracked_ptrs[i] = p;
                g_tracked_live++;
                break;
            }
        }
    }
    return p;
}

void __wrap_free(void *ptr) {
    if (g_track_heap && ptr != NULL) {
        int i;
        for (i = 0; i < MAX_TRACKED_PTRS; i++) {
            if (g_tracked_ptrs[i] == ptr) {
                g_tracked_ptrs[i] = NULL;
                g_tracked_live--;
                break;
            }
        }
    }
    __real_free(ptr);
}

static void heap_track_begin(int fail_at) {
    memset(g_tracked_ptrs, 0, sizeof(g_tracked_ptrs));
    g_tracked_live = 0;
    g_fail_malloc_at = fail_at;
    g_malloc_seq = 0;
    g_track_heap = 1;
}

static int heap_track_end(void) {
    int live = g_tracked_live;
    g_track_heap = 0;
    g_fail_malloc_at = 0;
    g_malloc_seq = 0;
    return live;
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

unsigned int cuda_to_nvml_map(unsigned int dev) {
    if (dev >= CUDA_DEVICE_MAX_COUNT) {
        return CUDA_DEVICE_MAX_COUNT;
    }
    return dev;
}

void count_memory_refusal(int cudadev) { (void)cudadev; }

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
    if (g_usage[dev] >= usage) {
        g_usage[dev] -= usage;
    } else {
        failures++;
        g_usage[dev] = 0;
    }
    return 0;
}

CUresult cuCtxGetDevice(CUdevice *device) {
    if (g_ctx_result == CUDA_SUCCESS && device != NULL) {
        *device = g_ctx_device;
    }
    return g_ctx_result;
}

static CUresult stub_cuStreamGetDevice(CUstream stream, CUdevice *dev) {
    if (stream == g_stream1) {
        *dev = 1;
        return CUDA_SUCCESS;
    }
    return CUDA_ERROR_INVALID_HANDLE;
}

static CUresult stub_cuStreamGetCaptureInfo_v2(CUstream stream,
                                               CUstreamCaptureStatus *status,
                                               cuuint64_t *id,
                                               CUgraph *graph,
                                               const CUgraphNode **deps,
                                               size_t *num_deps) {
    if (stream == NULL && g_ctx_result != CUDA_SUCCESS) return g_ctx_result;
    (void)deps;
    (void)num_deps;
    if (status != NULL) {
        *status = g_capture;
    }
    if (id != NULL) {
        *id = 0;
    }
    if (graph != NULL) {
        *graph = NULL;
    }
    return CUDA_SUCCESS;
}

static CUresult stub_cuMemAllocAsync(CUdeviceptr *dptr, size_t bytesize,
                                     CUstream stream) {
    (void)bytesize;
    (void)stream;
    g_alloc_calls++;
    g_gpu1_usage_at_alloc = g_usage[1];
    g_last_dptr_arg = dptr;
    if (dptr == NULL) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (g_alloc_result != CUDA_SUCCESS) {
        return g_alloc_result;
    }
    *dptr = ++g_next_ptr;
    return CUDA_SUCCESS;
}

static CUresult stub_cuMemAllocFromPoolAsync(CUdeviceptr *dptr, size_t bytesize,
                                             CUmemoryPool pool,
                                             CUstream stream) {
    (void)bytesize;
    (void)pool;
    (void)stream;
    g_pool_alloc_calls++;
    g_gpu1_usage_at_alloc = g_usage[1];
    g_last_dptr_arg = dptr;
    if (dptr == NULL) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (g_alloc_result != CUDA_SUCCESS) {
        return g_alloc_result;
    }
    *dptr = ++g_next_ptr;
    return CUDA_SUCCESS;
}

static CUresult stub_cuMemFreeAsync(CUdeviceptr dptr, CUstream stream) {
    (void)stream;
    g_free_calls++;
    g_last_freed = dptr;
    return g_free_result;
}

static CUresult stub_cuDeviceGetCount(int *count) {
    *count = g_device_count;
    return CUDA_SUCCESS;
}

static CUresult stub_cuDeviceGetDefaultMemPool(CUmemoryPool *pool,
                                               CUdevice dev) {
    if (dev == 0) {
        *pool = g_default_pool0;
        return CUDA_SUCCESS;
    }
    if (dev == 1) {
        *pool = g_default_pool1;
        return CUDA_SUCCESS;
    }
    return CUDA_ERROR_INVALID_DEVICE;
}

static CUresult stub_cuDeviceGetMemPool(CUmemoryPool *pool, CUdevice dev) {
    if (g_get_pool_result != CUDA_SUCCESS) {
        return g_get_pool_result;
    }
    return stub_cuDeviceGetDefaultMemPool(pool, dev);
}

static CUresult stub_cuMemGetDefaultMemPool(CUmemoryPool *pool,
                                            CUmemLocation *location,
                                            CUmemAllocationType type) {
    int alloc_type = type;
    if (pool == NULL || location == NULL) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (location->type == CU_MEM_LOCATION_TYPE_DEVICE && location->id == 0) {
        if (type == CU_MEM_ALLOCATION_TYPE_PINNED) {
            *pool = g_default_pool0;
            return CUDA_SUCCESS;
        }
        if (alloc_type == 0x2) {
            *pool = g_managed_def_pool0;
            return CUDA_SUCCESS;
        }
    }
    if (location->type == CU_MEM_LOCATION_TYPE_DEVICE && location->id == 1 &&
        type == CU_MEM_ALLOCATION_TYPE_PINNED) {
        *pool = g_default_pool1;
        return CUDA_SUCCESS;
    }
    if (location->type == CU_MEM_LOCATION_TYPE_HOST &&
        type == CU_MEM_ALLOCATION_TYPE_PINNED) {
        *pool = g_host_def_pool;
        return CUDA_SUCCESS;
    }
    if (location->type == CU_MEM_LOCATION_TYPE_HOST_NUMA &&
        location->id == 0 && type == CU_MEM_ALLOCATION_TYPE_PINNED) {
        *pool = g_host_numa_pool;
        return CUDA_SUCCESS;
    }
    return CUDA_ERROR_NOT_SUPPORTED;
}

static CUresult stub_cuMemGetMemPool(CUmemoryPool *pool,
                                     CUmemLocation *location,
                                     CUmemAllocationType type) {
    int alloc_type = type;
    if (pool == NULL || location == NULL) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (location->type == CU_MEM_LOCATION_TYPE_DEVICE && location->id == 0 &&
        alloc_type == 0x2) {
        *pool = g_managed_cur_pool0;
        return CUDA_SUCCESS;
    }
    return stub_cuMemGetDefaultMemPool(pool, location, type);
}

static CUresult stub_cuMemPoolCreate(CUmemoryPool *pool,
                                     const CUmemPoolProps *props) {
    g_pool_create_calls++;
    if (pool == NULL || props == NULL) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (g_pool_create_result != CUDA_SUCCESS) {
        return g_pool_create_result;
    }
    if (props->location.type == CU_MEM_LOCATION_TYPE_DEVICE) {
        *pool = g_created_pool0;
    } else {
        *pool = g_created_host_pool;
    }
    return CUDA_SUCCESS;
}

static CUresult stub_cuMemPoolDestroy(CUmemoryPool pool) {
    (void)pool;
    return CUDA_SUCCESS;
}

static CUresult stub_cuMemPoolGetAttribute(CUmemoryPool pool,
                                           CUmemPool_attribute attr,
                                           void *value) {
    (void)pool;
    (void)attr;
    if (g_pool_attr_result != CUDA_SUCCESS) {
        return g_pool_attr_result;
    }
#if CUDA_VERSION >= 13020
    if (attr == CU_MEMPOOL_ATTR_LOCATION_TYPE) {
        g_location_queries++;
        *(CUmemLocationType *)value = g_location.type;
        return CUDA_SUCCESS;
    }
    if (attr == CU_MEMPOOL_ATTR_LOCATION_ID) {
        g_location_queries++;
        *(int *)value = g_location.id;
        return CUDA_SUCCESS;
    }
#endif
    /* A pool keeps freed memory until a trim or synchronization releases it. */
    cuuint64_t high = attr == CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT ? g_pool_reserved : 50 * MIB;
    memcpy(value, &high, sizeof(high));
    return CUDA_SUCCESS;
}

static CUresult stub_cuMemPoolTrimTo(CUmemoryPool pool, size_t keep) {
    (void)pool;
    (void)keep;
    return CUDA_SUCCESS;
}

/* The pool releases its idle memory, as at a synchronization. */
static void trim_pool(CUmemoryPool pool) {
    g_pool_reserved = 0;
    cuMemPoolTrimTo(pool, 0);
    g_pool_reserved = 50 * MIB;
}

static void reset_state(allocated_list *list) {
    memset(g_limit, 0, sizeof(g_limit));
    g_ctx_device = 0;
    g_ctx_result = CUDA_SUCCESS;
    g_device_count = 2;
    g_alloc_result = CUDA_SUCCESS;
    g_free_result = CUDA_SUCCESS;
    g_get_pool_result = CUDA_SUCCESS;
    g_pool_attr_result = CUDA_SUCCESS;
    g_pool_create_calls = 0;
    g_pool_create_result = CUDA_SUCCESS;
    g_gpu1_usage_at_alloc = 0;
    g_alloc_calls = 0;
    g_pool_alloc_calls = 0;
    g_free_calls = 0;
    g_last_freed = 0;
    g_last_dptr_arg = NULL;
    if (list != NULL) {
        while (list->head != NULL) {
            allocated_list_entry *e = list->head;
            LIST_REMOVE(list, e);
        }
    }
    CUmemoryPool pools[] = {g_pool1, g_default_pool0, g_default_pool1, g_created_pool0,
                            g_managed_def_pool0, g_managed_cur_pool0};
    for (size_t i = 0; i < sizeof(pools) / sizeof(pools[0]); i++) trim_pool(pools[i]);
    memset(g_usage, 0, sizeof(g_usage));
    if (list != NULL) {
        free(list->buckets);
        LIST_INIT(list);
    }
}

static void test_partial_pool_refund(allocated_list *list) {
    /* Simulate partial pool reuse with the stub's fixed 50 MiB high-water. */
    reset_state(list);
    g_limit[1] = 100 * MIB;
    CUdeviceptr first = 0, ptr = 0;
    check_eq("partial reuse first", cuMemAllocAsync(&first, 40 * MIB, g_stream1),
             CUDA_SUCCESS);
    check_eq("partial reuse second", cuMemAllocAsync(&ptr, 20 * MIB, g_stream1),
             CUDA_SUCCESS);
    check_u64("partial reuse reserved", g_gpu1_usage_at_alloc, 70 * MIB);
    check_u64("partial reuse charged", g_usage[1], 50 * MIB);
    check_eq("partial reuse free second", cuMemFreeAsync(ptr, g_stream1), CUDA_SUCCESS);
    trim_pool(g_default_pool1);
    check_u64("partial reuse remaining", g_usage[1], 40 * MIB);
    check_eq("partial reuse free first", cuMemFreeAsync(first, g_stream1), CUDA_SUCCESS);
    trim_pool(g_default_pool1);
    check_u64("partial reuse released", g_usage[1], 0);
}

static void test_pool_async_stream_device_and_no_context(allocated_list *list) {
    CUdeviceptr ptr = 0xdeadULL;
    CUresult res;

    /* 1. GPU 1's pool on GPU 1 stream while current context is on full GPU 0. */
    reset_state(list);
    g_ctx_device = 0;
    g_limit[0] = 100 * MIB;
    g_usage[0] = 90 * MIB;
    g_limit[1] = 100 * MIB;
    g_usage[1] = 0;
    res = cuMemAllocFromPoolAsync(&ptr, 50 * MIB, g_default_pool1, g_stream1);
    check_eq("pool async cross-dev status", res, CUDA_SUCCESS);
    check_eq("pool async cross-dev calls", g_pool_alloc_calls, 1);
    check_u64("pool async cross-dev gpu0 usage", g_usage[0], 90 * MIB);
    check_u64("pool async cross-dev gpu1 usage", g_usage[1], 50 * MIB);
    if (res == CUDA_SUCCESS) {
        g_free_result = CUDA_ERROR_INVALID_CONTEXT;
        res = cuMemFreeAsync(ptr, NULL);
        check_eq("rejected free status", res, CUDA_ERROR_INVALID_CONTEXT);
        check_eq("rejected free driver calls", g_free_calls, 1);
        check_eq("rejected free remains tracked", allocated_list_find(list, ptr) != NULL, 1);
        check_u64("rejected free pool limit", list->limit, 50 * MIB);
        check_u64("rejected free gpu1 usage", g_usage[1], 50 * MIB);

        g_free_result = CUDA_SUCCESS;
        res = cuMemFreeAsync(ptr, g_stream1);
        check_eq("pool async cross-dev free status", res, CUDA_SUCCESS);
        check_eq("retried free driver calls", g_free_calls, 2);
        trim_pool(g_default_pool1);
        check_u64("retried free pool limit", list->limit, 0);
        check_u64("retried free list length", list->length, 0);
        check_u64("pool async cross-dev gpu1 usage after free", g_usage[1], 0);
    }

    /* Neither the context nor the stream identifies an imported pool. */
    reset_state(list);
    g_ctx_result = CUDA_ERROR_INVALID_CONTEXT;
    ptr = 0xdeadULL;
    g_capture = CU_STREAM_CAPTURE_STATUS_ACTIVE;
    res = cuMemAllocFromPoolAsync(&ptr, 20 * MIB, g_pool1, g_stream1);
    check_eq("unknown captured pool", res, CUDA_ERROR_NOT_SUPPORTED);
    check_eq("no capture attribute queries", g_location_queries, 0);
    g_capture = CU_STREAM_CAPTURE_STATUS_NONE;
#if CUDA_VERSION >= 13020
    g_location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    g_location.id = 0;
    g_limit[0] = 100 * MIB;
    g_usage[0] = 90 * MIB;
    res = cuMemAllocFromPoolAsync(&ptr, 20 * MIB, g_pool1, g_stream1);
    check_eq("imported pool on full GPU 0", res, CUDA_ERROR_OUT_OF_MEMORY);
    check_eq("queried pool type and device", g_location_queries, 2);
#else
    res = cuMemAllocFromPoolAsync(&ptr, 20 * MIB, g_pool1, g_stream1);
    check_eq("unknown pool without location attributes", res, CUDA_ERROR_NOT_SUPPORTED);
#endif
    check_eq("rejected pool driver calls", g_pool_alloc_calls, 0);
    check_u64("rejected pool ptr untouched", ptr, 0xdeadULL);
#if CUDA_VERSION >= 13020
    g_pool_attr_result = CUDA_ERROR_INVALID_VALUE;
    res = cuMemAllocFromPoolAsync(&ptr, 20 * MIB, g_pool1, g_stream1);
    check_eq("unsupported pool attributes", res, CUDA_ERROR_INVALID_VALUE);
    check_eq("unknown pool not allocated", g_pool_alloc_calls, 0);
    g_pool_attr_result = CUDA_SUCCESS;

    g_location.type = CU_MEM_LOCATION_TYPE_HOST;
    res = cuMemAllocFromPoolAsync(&ptr, 20 * MIB, g_pool1, g_stream1);
    check_eq("imported host pool", res, CUDA_SUCCESS);
    check_u64("host leaves GPU 0 usage", g_usage[0], 90 * MIB);
    check_u64("host leaves GPU 1 usage", g_usage[1], 0);
    if (res == CUDA_SUCCESS) check_eq("host pool free", cuMemFreeAsync(ptr, g_stream1), CUDA_SUCCESS);
#endif

    /* A known pool still works without a current context. */
    reset_state(list);
    g_ctx_result = CUDA_ERROR_INVALID_CONTEXT;
    g_limit[1] = 100 * MIB;
    g_pool_reserved = 20 * MIB;
    res = cuMemAllocFromPoolAsync(&ptr, 20 * MIB, g_default_pool1, g_stream1);
    check_eq("pool async no-ctx named stream status", res, CUDA_SUCCESS);
    check_u64("pool async no-ctx named stream gpu1 usage", g_usage[1], 20 * MIB);
    if (res == CUDA_SUCCESS) {
        res = cuMemFreeAsync(ptr, g_stream1);
        check_eq("pool async no-ctx named stream free", res, CUDA_SUCCESS);
    }

    /* A default stream still needs a current context even when the pool is known. */
    reset_state(list);
    g_ctx_result = CUDA_ERROR_INVALID_CONTEXT;
    ptr = 0xdeadULL;
    res = cuMemAllocFromPoolAsync(&ptr, 20 * MIB, g_default_pool1, NULL);
    check_eq("pool async no-ctx default stream status", res, CUDA_ERROR_INVALID_CONTEXT);
    check_eq("pool async no-ctx default stream driver calls", g_pool_alloc_calls, 0);
    check_u64("pool async no-ctx default stream ptr untouched", ptr, 0xdeadULL);
}

static void test_null_dptr_forwarded(allocated_list *list) {
    CUresult res;

    reset_state(list);
    g_limit[1] = 100 * MIB;
    res = cuMemAllocAsync(NULL, 4 * MIB, g_stream1);
    check_eq("cuMemAllocAsync(NULL) status", res, CUDA_ERROR_INVALID_VALUE);
    check_eq("cuMemAllocAsync(NULL) driver calls", g_alloc_calls, 1);
    if (g_last_dptr_arg != NULL) {
        fprintf(stderr, "FAIL cuMemAllocAsync(NULL): expected NULL dptr arg\n");
        failures++;
    }

    reset_state(list);
    g_limit[1] = 100 * MIB;
    res = cuMemAllocFromPoolAsync(NULL, 4 * MIB, g_pool1, g_stream1);
    check_eq("cuMemAllocFromPoolAsync(NULL) status", res,
             CUDA_ERROR_INVALID_VALUE);
    check_eq("cuMemAllocFromPoolAsync(NULL) driver calls",
             g_pool_alloc_calls, 1);
    if (g_last_dptr_arg != NULL) {
        fprintf(stderr,
                "FAIL cuMemAllocFromPoolAsync(NULL): expected NULL dptr arg\n");
        failures++;
    }

    reset_state(list);
    cuda_library_entry[OVERRIDE_cuMemAllocAsync].fn_ptr = NULL;
    res = cuMemAllocAsync(NULL, 4 * MIB, g_stream1);
    check_eq("cuMemAllocAsync missing entry", res, CUDA_ERROR_NOT_SUPPORTED);
    cuda_library_entry[OVERRIDE_cuMemAllocAsync].fn_ptr = stub_cuMemAllocAsync;

    cuda_library_entry[OVERRIDE_cuMemAllocFromPoolAsync].fn_ptr = NULL;
    res = cuMemAllocFromPoolAsync(NULL, 4 * MIB, g_pool1, g_stream1);
    check_eq("cuMemAllocFromPoolAsync missing entry", res,
             CUDA_ERROR_NOT_SUPPORTED);
    cuda_library_entry[OVERRIDE_cuMemAllocFromPoolAsync].fn_ptr =
        stub_cuMemAllocFromPoolAsync;
}

static void test_failure_paths_no_leaks(allocated_list *list) {
    CUdeviceptr ptr;
    CUresult res;
    int leaked;

    /* #559: the reservation must already be visible when the driver runs,
     * and a rejected allocation must return the entire reservation. */
    reset_state(list);
    g_limit[1] = 100 * MIB;
    g_alloc_result = CUDA_ERROR_OUT_OF_MEMORY;
    ptr = 0xbeefULL;
    heap_track_begin(0);
    res = cuMemAllocAsync(&ptr, 4 * MIB, g_stream1);
    leaked = heap_track_end();
    check_eq("alloc async driver-fail status", res, CUDA_ERROR_OUT_OF_MEMORY);
    check_u64("alloc async driver-fail reserved", g_gpu1_usage_at_alloc, 4 * MIB);
    check_u64("alloc async driver-fail refunded", g_usage[1], 0);
    check_eq("alloc async driver-fail heap leaks", leaked, 0);
    check_eq("alloc async driver-fail free calls", g_free_calls, 0);
    check_u64("alloc async driver-fail ptr untouched", ptr, 0xbeefULL);

    /* 2. Driver failure in cuMemAllocFromPoolAsync must not leak list entry. */
    reset_state(list);
    g_limit[1] = 100 * MIB;
    g_alloc_result = CUDA_ERROR_OUT_OF_MEMORY;
    ptr = 0xbeefULL;
    heap_track_begin(0);
    res = cuMemAllocFromPoolAsync(&ptr, 4 * MIB, g_default_pool1, g_stream1);
    leaked = heap_track_end();
    check_eq("pool async driver-fail status", res, CUDA_ERROR_OUT_OF_MEMORY);
    check_u64("pool async driver-fail reserved", g_gpu1_usage_at_alloc, 4 * MIB);
    check_u64("pool async driver-fail refunded", g_usage[1], 0);
    check_eq("pool async driver-fail heap leaks", leaked, 0);
    check_eq("pool async driver-fail free calls", g_free_calls, 0);
    check_u64("pool async driver-fail ptr untouched", ptr, 0xbeefULL);

    /* 3. cuDeviceGetMemPool failure rejects before touching the driver. */
    reset_state(list);
    g_limit[1] = 100 * MIB;
    g_get_pool_result = CUDA_ERROR_INVALID_VALUE;
    ptr = 0xbeefULL;
    heap_track_begin(0);
    res = cuMemAllocAsync(&ptr, 4 * MIB, g_stream1);
    leaked = heap_track_end();
    check_eq("get-pool fail status", res, CUDA_ERROR_INVALID_VALUE);
    check_eq("get-pool fail driver allocs", g_alloc_calls + g_pool_alloc_calls, 0);
    check_u64("get-pool fail refunded", g_usage[1], 0);
    check_eq("get-pool fail heap leaks", leaked, 0);
    check_eq("get-pool fail gpu free calls", g_free_calls, 0);
    check_u64("get-pool fail ptr untouched", ptr, 0xbeefULL);

    /* 3b. Even without cuMemFreeAsync, pre-alloc pool failure allocates nothing. */
    reset_state(list);
    g_limit[1] = 100 * MIB;
    g_get_pool_result = CUDA_ERROR_INVALID_VALUE;
    cuda_library_entry[OVERRIDE_cuMemFreeAsync].fn_ptr = NULL;
    res = cuMemAllocAsync(&ptr, 4 * MIB, g_stream1);
    cuda_library_entry[OVERRIDE_cuMemFreeAsync].fn_ptr = stub_cuMemFreeAsync;
    check_eq("get-pool missing free status", res, CUDA_ERROR_INVALID_VALUE);
    check_u64("get-pool missing free unallocated", g_usage[1], 0);

    /* 4. cuMemPoolGetAttribute failure frees GPU alloc and list entry. */
    reset_state(list);
    g_limit[1] = 100 * MIB;
    g_pool_attr_result = CUDA_ERROR_INVALID_VALUE;
    ptr = 0xbeefULL;
    heap_track_begin(0);
    res = cuMemAllocFromPoolAsync(&ptr, 4 * MIB, g_default_pool1, g_stream1);
    leaked = heap_track_end();
    check_eq("pool-attr fail status", res, CUDA_ERROR_INVALID_VALUE);
    check_u64("pool-attr fail refunded", g_usage[1], 0);
    check_eq("pool-attr fail heap leaks", leaked, 0);
    check_eq("pool-attr fail gpu free calls", g_free_calls, 1);
    check_u64("pool-attr fail ptr untouched", ptr, 0xbeefULL);

    /* 4b. A failed or missing rollback keeps the quota but releases host entries. */
    reset_state(list);
    g_limit[1] = 100 * MIB;
    g_pool_attr_result = CUDA_ERROR_INVALID_VALUE;
    cuda_library_entry[OVERRIDE_cuMemFreeAsync].fn_ptr = NULL;
    res = cuMemAllocAsync(&ptr, 4 * MIB, g_stream1);
    cuda_library_entry[OVERRIDE_cuMemFreeAsync].fn_ptr = stub_cuMemFreeAsync;
    check_eq("pool-attr missing free status", res, CUDA_ERROR_INVALID_VALUE);
    check_u64("pool-attr missing free retained", g_usage[1], 4 * MIB);

    reset_state(list);
    g_limit[1] = 100 * MIB;
    g_pool_attr_result = CUDA_ERROR_INVALID_VALUE;
    g_free_result = CUDA_ERROR_UNKNOWN;
    ptr = 0xbeefULL;
    heap_track_begin(0);
    res = cuMemAllocFromPoolAsync(&ptr, 4 * MIB, g_default_pool1, g_stream1);
    leaked = heap_track_end();
    check_eq("rollback free-fail status", res, CUDA_ERROR_INVALID_VALUE);
    check_u64("rollback free-fail retained", g_usage[1], 4 * MIB);
    check_eq("rollback free-fail heap leaks", leaked, 0);
    check_eq("rollback free-fail free calls", g_free_calls, 1);
    check_u64("rollback free-fail ptr untouched", ptr, 0xbeefULL);

    /* 5. First and second malloc failure in entry creation return OOM, 0 leaks. */
    for (int fail_at = 1; fail_at <= 2; fail_at++) {
        reset_state(list);
        g_limit[1] = 100 * MIB;
        ptr = 0xbeefULL;
        heap_track_begin(fail_at);
        res = cuMemAllocAsync(&ptr, 4 * MIB, g_stream1);
        leaked = heap_track_end();
        check_eq("alloc async malloc-fail status", res,
                 CUDA_ERROR_OUT_OF_MEMORY);
        check_eq("alloc async malloc-fail driver calls",
                 g_alloc_calls + g_pool_alloc_calls, 0);
        check_eq("alloc async malloc-fail heap leaks", leaked, 0);
        check_u64("alloc async malloc-fail refunded", g_usage[0] + g_usage[1], 0);
        check_u64("alloc async malloc-fail ptr untouched", ptr, 0xbeefULL);

        reset_state(list);
        g_limit[1] = 100 * MIB;
        ptr = 0xbeefULL;
        heap_track_begin(fail_at);
        res = cuMemAllocFromPoolAsync(&ptr, 4 * MIB, g_default_pool1, g_stream1);
        leaked = heap_track_end();
        check_eq("pool async malloc-fail status", res,
                 CUDA_ERROR_OUT_OF_MEMORY);
        check_eq("pool async malloc-fail driver calls", g_pool_alloc_calls, 0);
        check_eq("pool async malloc-fail heap leaks", leaked, 0);
        check_u64("pool async malloc-fail refunded", g_usage[0] + g_usage[1], 0);
        check_u64("pool async malloc-fail ptr untouched", ptr, 0xbeefULL);
    }
}

static void test_pool_owner_beats_stream_device(allocated_list *list) {
    CUmemPoolProps props = {0};
    CUmemoryPool created = NULL;
    CUdeviceptr ptr = 0xdeadULL;
    CUresult res;
    int leaked;

    /* 1. Explicit pool created on GPU 0, used on stream belonging to full GPU 1. */
    reset_state(list);
    g_ctx_device = 1;
    g_limit[0] = 100 * MIB;
    g_usage[0] = 0;
    g_limit[1] = 100 * MIB;
    g_usage[1] = 90 * MIB;

    props.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
    props.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    props.location.id = 0;

    heap_track_begin(0);
    res = cuMemPoolCreate(&created, &props);
    check_eq("pool create status", res, CUDA_SUCCESS);

    res = cuMemAllocFromPoolAsync(&ptr, 50 * MIB, created, g_stream1);
    check_eq("explicit pool0 on stream1 status", res, CUDA_SUCCESS);
    check_u64("explicit pool0 on stream1 gpu0 usage", g_usage[0], 50 * MIB);
    check_u64("explicit pool0 on stream1 gpu1 usage", g_usage[1], 90 * MIB);

    /* Quota on pool's GPU 0 must block another 60 MiB even if GPU 1 were empty. */
    g_usage[1] = 0;
    res = cuMemAllocFromPoolAsync(&ptr, 60 * MIB, created, g_stream1);
    check_eq("explicit pool0 quota enforced", res, CUDA_ERROR_OUT_OF_MEMORY);

    res = cuMemFreeAsync(ptr, g_stream1);
    check_eq("explicit pool0 free status", res, CUDA_SUCCESS);
    trim_pool(created);
    check_u64("explicit pool0 gpu0 usage after free", g_usage[0], 0);

    res = cuMemPoolDestroy(created);
    check_eq("pool destroy status", res, CUDA_SUCCESS);
    leaked = heap_track_end();
    check_eq("pool create/destroy heap leaks", leaked, 0);

    /* 1b. Registry malloc failure fails cuMemPoolCreate before driver call. */
    reset_state(list);
    created = NULL;
    heap_track_begin(1);
    res = cuMemPoolCreate(&created, &props);
    leaked = heap_track_end();
    check_eq("pool create malloc-fail status", res, CUDA_ERROR_OUT_OF_MEMORY);
    check_eq("pool create malloc-fail driver calls", g_pool_create_calls, 0);
    check_eq("pool create malloc-fail heap leaks", leaked, 0);

    /* 1c. Driver failure in cuMemPoolCreate frees pre-allocated entry. */
    reset_state(list);
    g_pool_create_result = CUDA_ERROR_INVALID_VALUE;
    heap_track_begin(0);
    res = cuMemPoolCreate(&created, &props);
    leaked = heap_track_end();
    check_eq("pool create driver-fail status", res, CUDA_ERROR_INVALID_VALUE);
    check_eq("pool create driver-fail driver calls", g_pool_create_calls, 1);
    check_eq("pool create driver-fail heap leaks", leaked, 0);

    /* 2. Device default pool of GPU 0 used on stream belonging to full GPU 1. */
    reset_state(list);
    g_ctx_device = 1;
    g_limit[0] = 100 * MIB;
    g_usage[0] = 0;
    g_limit[1] = 100 * MIB;
    g_usage[1] = 90 * MIB;

    res = cuMemAllocFromPoolAsync(&ptr, 50 * MIB, g_default_pool0, g_stream1);
    check_eq("default pool0 on stream1 status", res, CUDA_SUCCESS);
    check_u64("default pool0 on stream1 gpu0 usage", g_usage[0], 50 * MIB);
    check_u64("default pool0 on stream1 gpu1 usage", g_usage[1], 90 * MIB);
    if (res == CUDA_SUCCESS) {
        res = cuMemFreeAsync(ptr, g_stream1);
        check_eq("default pool0 free status", res, CUDA_SUCCESS);
        trim_pool(g_default_pool0);
        check_u64("default pool0 gpu0 usage after free", g_usage[0], 0);
    }

    /* 3. CUDA 13 default managed pool on GPU 0 used on nearly-full GPU 1 stream. */
    reset_state(list);
    g_ctx_device = 1;
    g_limit[0] = 100 * MIB;
    g_usage[0] = 0;
    g_limit[1] = 100 * MIB;
    g_usage[1] = 90 * MIB;
    res = cuMemAllocFromPoolAsync(&ptr, 50 * MIB, g_managed_def_pool0,
                                  g_stream1);
    check_eq("default managed pool0 on stream1 status", res, CUDA_SUCCESS);
    check_u64("default managed pool0 gpu0 usage", g_usage[0], 50 * MIB);
    check_u64("default managed pool0 gpu1 usage", g_usage[1], 90 * MIB);
    if (res == CUDA_SUCCESS) {
        check_eq("default managed pool0 free", cuMemFreeAsync(ptr, g_stream1),
                 CUDA_SUCCESS);
        trim_pool(g_managed_def_pool0);
        check_u64("default managed pool0 gpu0 after free", g_usage[0], 0);
    }

    /* 4. CUDA 13 current managed pool on GPU 0 used on nearly-full GPU 1 stream. */
    reset_state(list);
    g_ctx_device = 1;
    g_limit[0] = 100 * MIB;
    g_usage[0] = 0;
    g_limit[1] = 100 * MIB;
    g_usage[1] = 90 * MIB;
    res = cuMemAllocFromPoolAsync(&ptr, 50 * MIB, g_managed_cur_pool0,
                                  g_stream1);
    check_eq("current managed pool0 on stream1 status", res, CUDA_SUCCESS);
    check_u64("current managed pool0 gpu0 usage", g_usage[0], 50 * MIB);
    check_u64("current managed pool0 gpu1 usage", g_usage[1], 90 * MIB);
    if (res == CUDA_SUCCESS) {
        check_eq("current managed pool0 free", cuMemFreeAsync(ptr, g_stream1),
                 CUDA_SUCCESS);
        trim_pool(g_managed_cur_pool0);
        check_u64("current managed pool0 gpu0 after free", g_usage[0], 0);
    }

    /* 5. Built-in host and host-NUMA pools bypass GPU VRAM quota even when all
     * GPUs are full. */
    reset_state(list);
    g_ctx_device = 1;
    g_limit[0] = 100 * MIB;
    g_usage[0] = 90 * MIB;
    g_limit[1] = 100 * MIB;
    g_usage[1] = 90 * MIB;
    res = cuMemAllocFromPoolAsync(&ptr, 50 * MIB, g_host_def_pool, g_stream1);
    check_eq("host default pool status", res, CUDA_SUCCESS);
    check_u64("host default pool gpu0 untouched", g_usage[0], 90 * MIB);
    check_u64("host default pool gpu1 untouched", g_usage[1], 90 * MIB);
    check_eq("host default pool free", cuMemFreeAsync(ptr, g_stream1),
             CUDA_SUCCESS);

    res = cuMemAllocFromPoolAsync(&ptr, 50 * MIB, g_host_numa_pool, g_stream1);
    check_eq("host numa pool status", res, CUDA_SUCCESS);
    check_u64("host numa pool gpu0 untouched", g_usage[0], 90 * MIB);
    check_u64("host numa pool gpu1 untouched", g_usage[1], 90 * MIB);
    check_eq("host numa pool free", cuMemFreeAsync(ptr, g_stream1),
             CUDA_SUCCESS);

    /* 6. Explicit cuMemPoolCreate host pool bypasses GPU VRAM quota with zero
     * heap leaks across create/alloc/free/destroy and malloc failure. */
    reset_state(list);
    g_limit[0] = 100 * MIB;
    g_usage[0] = 90 * MIB;
    g_limit[1] = 100 * MIB;
    g_usage[1] = 90 * MIB;
    memset(&props, 0, sizeof(props));
    props.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
    props.location.type = CU_MEM_LOCATION_TYPE_HOST;
    props.location.id = 0;

    heap_track_begin(0);
    created = NULL;
    res = cuMemPoolCreate(&created, &props);
    check_eq("host pool create status", res, CUDA_SUCCESS);
    res = cuMemAllocFromPoolAsync(&ptr, 50 * MIB, created, g_stream1);
    check_eq("host custom pool alloc status", res, CUDA_SUCCESS);
    check_u64("host custom pool gpu0 untouched", g_usage[0], 90 * MIB);
    check_u64("host custom pool gpu1 untouched", g_usage[1], 90 * MIB);
    check_eq("host custom pool free", cuMemFreeAsync(ptr, g_stream1),
             CUDA_SUCCESS);
    check_eq("host custom pool destroy", cuMemPoolDestroy(created),
             CUDA_SUCCESS);
    leaked = heap_track_end();
    check_eq("host custom pool lifecycle heap leaks", leaked, 0);

    reset_state(list);
    created = NULL;
    heap_track_begin(1);
    res = cuMemPoolCreate(&created, &props);
    leaked = heap_track_end();
    check_eq("host pool create malloc-fail status", res,
             CUDA_ERROR_OUT_OF_MEMORY);
    check_eq("host pool create malloc-fail driver calls", g_pool_create_calls,
             0);
    check_eq("host pool create malloc-fail heap leaks", leaked, 0);
}

static CUresult stub_cuMemAlloc(CUdeviceptr *dptr, size_t size) {
    (void)size;
    g_alloc_calls++;
    if (g_alloc_result == CUDA_SUCCESS) *dptr = g_next_ptr++;
    return g_alloc_result;
}

static CUresult stub_cuMemAllocManaged(CUdeviceptr *dptr, size_t size, unsigned int flags) {
    (void)flags;
    return stub_cuMemAlloc(dptr, size);
}

static CUresult stub_cuMemFree(CUdeviceptr dptr) {
    g_last_freed = dptr;
    g_free_calls++;
    return g_free_result;
}

static CUdeviceptr replacement;

static CUresult stub_free_with_pool_reuse(CUdeviceptr dptr) {
    (void)dptr;
    /* Simulate another allocation as soon as the driver releases the backing.
     * If the allocator is locked, the allocation must wait until free returns. */
    if (pthread_mutex_trylock(&mutex) == 0) {
        pthread_mutex_unlock(&mutex);
        check_eq("reuse during free", cuMemAllocAsync(&replacement, 50 * MIB, g_stream1), CUDA_SUCCESS);
    }
    return CUDA_SUCCESS;
}

static void test_mixed_frees(allocated_list *list) {
    allocated_list sync_list = {0};
    CUdeviceptr ptr = 0;
    reset_state(list);
    device_overallocated = &sync_list;
    cuda_library_entry[OVERRIDE_cuMemAlloc_v2].fn_ptr = stub_cuMemAlloc;
    cuda_library_entry[OVERRIDE_cuMemFree_v2].fn_ptr = stub_cuMemFree;

    check_eq("sync allocation", cuMemAlloc_v2(&ptr, MIB), CUDA_SUCCESS);
    check_u64("sync charged", g_usage[0], MIB);
    g_free_result = CUDA_ERROR_INVALID_VALUE;
    check_eq("async rejection", cuMemFreeAsync(ptr, NULL), CUDA_ERROR_INVALID_VALUE);
    check_u64("sync charge retained", g_usage[0], MIB);
    g_free_result = CUDA_SUCCESS;
    check_eq("async retry", cuMemFreeAsync(ptr, NULL), CUDA_SUCCESS);
    check_u64("sync refund", g_usage[0], 0);
    check_u64("sync entries", sync_list.length, 0);

    g_pool_reserved = 4 * MIB;
    check_eq("async allocation", cuMemAllocAsync(&ptr, 4 * MIB, g_stream1), CUDA_SUCCESS);
    g_free_result = CUDA_ERROR_INVALID_VALUE;
    check_eq("sync rejection", cuMemFree_v2(ptr), CUDA_ERROR_INVALID_VALUE);
    check_u64("pool charge retained", list->limit, 4 * MIB);
    check_u64("device charge retained", g_usage[1], 4 * MIB);
    g_free_result = CUDA_SUCCESS;
    check_eq("sync retry", cuMemFree_v2(ptr), CUDA_SUCCESS);
    trim_pool(g_default_pool1);
    check_u64("async refund", g_usage[1], 0);
    check_u64("pool refund", list->limit, 0);
    check_u64("async entries", list->length, 0);
    check_eq("native free calls", g_free_calls, 4);

    /* The second allocation raises the accounted pool usage by only 10 MiB.
     * A synchronous free must refund its 10 MiB charge, not its 20 MiB size. */
    CUdeviceptr first;
    check_eq("partial pool first", cuMemAllocAsync(&first, 40 * MIB, g_stream1), CUDA_SUCCESS);
    check_eq("partial explicit pool",
             cuMemAllocFromPoolAsync(&ptr, 20 * MIB, g_default_pool1, g_stream1), CUDA_SUCCESS);
    check_u64("partial pool charge", list->limit, 50 * MIB);
    g_free_result = CUDA_ERROR_INVALID_VALUE;
    check_eq("partial sync rejection", cuMemFree_v2(ptr), CUDA_ERROR_INVALID_VALUE);
    check_u64("partial failure retained on owner", g_usage[1], 50 * MIB);
    g_free_result = CUDA_SUCCESS;
    check_eq("partial sync retry", cuMemFree_v2(ptr), CUDA_SUCCESS);
    trim_pool(g_default_pool1);
    check_u64("live owner charge", g_usage[1], 40 * MIB);
    check_u64("live pool charge", list->limit, 40 * MIB);
    check_eq("partial first free", cuMemFree_v2(first), CUDA_SUCCESS);
    trim_pool(g_default_pool1);
    check_u64("pool fully refunded", list->limit, 0);
    check_u64("owner fully refunded", g_usage[1], 0);

    /* The stub pool's high watermark stays at 50 MiB across reuse. */
    cuda_library_entry[OVERRIDE_cuMemFree_v2].fn_ptr = stub_free_with_pool_reuse;
    check_eq("fill pool", cuMemAllocAsync(&ptr, 50 * MIB, g_stream1), CUDA_SUCCESS);
    check_eq("sync free before reuse", cuMemFree_v2(ptr), CUDA_SUCCESS);
    if (replacement == 0) {
        check_eq("reuse after free", cuMemAllocAsync(&replacement, 50 * MIB, g_stream1), CUDA_SUCCESS);
    }
    check_u64("replacement device charge", g_usage[1], 50 * MIB);
    check_u64("replacement pool charge", list->limit, 50 * MIB);
    check_eq("free replacement", cuMemFreeAsync(replacement, g_stream1), CUDA_SUCCESS);
    trim_pool(g_default_pool1);
    check_u64("replacement refunded", g_usage[1], 0);
    reset_state(&sync_list);
    device_overallocated = NULL;
}

static void test_sync_metadata_failure(allocated_list *list) {
    cuda_library_entry[OVERRIDE_cuMemAlloc_v2].fn_ptr = stub_cuMemAlloc;
    cuda_library_entry[OVERRIDE_cuMemFree_v2].fn_ptr = stub_cuMemFree;
    for (int allocation = 1; allocation <= 2; allocation++) {
        reset_state(list);
        const CUdeviceptr sentinel = 0x1234;
        CUdeviceptr ptr = sentinel;
        heap_track_begin(allocation);
        CUresult res = cuMemAlloc_v2(&ptr, MIB);
        int leaked = heap_track_end();
        check_eq("sync metadata OOM result", res, CUDA_ERROR_OUT_OF_MEMORY);
        check_u64("sync metadata OOM pointer", ptr, sentinel);
        check_eq("sync metadata OOM driver allocations", g_alloc_calls, 0);
        check_eq("sync metadata OOM driver frees", g_free_calls, 0);
        check_eq("sync metadata OOM live entries", leaked, 0);
        check_u64("sync metadata OOM charged bytes", g_usage[0], 0);
    }

    reset_state(list);
    g_alloc_result = CUDA_ERROR_OUT_OF_MEMORY;
    const CUdeviceptr sentinel = 0x1234;
    CUdeviceptr ptr = sentinel;
    heap_track_begin(0);
    CUresult res = cuMemAlloc_v2(&ptr, MIB);
    int leaked = heap_track_end();
    check_eq("sync driver failure result", res, CUDA_ERROR_OUT_OF_MEMORY);
    check_u64("sync driver failure pointer", ptr, sentinel);
    check_eq("sync driver failure calls", g_alloc_calls, 1);
    check_eq("sync driver failure live entries", leaked, 0);
    check_u64("sync driver failure charged bytes", g_usage[0], 0);
}

static void test_managed_rollback(allocated_list *list) {
    const struct {
        int has_free;
        CUresult free_result;
        size_t expected_usage;
    } cases[] = {
        {1, CUDA_SUCCESS, 2 * MIB},
        {1, CUDA_ERROR_UNKNOWN, 3 * MIB},
        {0, CUDA_SUCCESS, 3 * MIB},
    };
    cuda_library_entry[OVERRIDE_cuMemAllocManaged].fn_ptr = stub_cuMemAllocManaged;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        reset_state(list);
        g_usage[0] = 2 * MIB;
        g_free_result = cases[i].free_result;
        cuda_library_entry[OVERRIDE_cuMemFree_v2].fn_ptr = cases[i].has_free ? stub_cuMemFree : NULL;

        /* Fail the host tracking entry after CUDA has allocated the memory. */
        const CUdeviceptr allocated = g_next_ptr;
        CUdeviceptr ptr = 0;
        heap_track_begin(1);
        CUresult res = cuMemAllocManaged(&ptr, MIB, CU_MEM_ATTACH_GLOBAL);
        int leaked = heap_track_end();
        check_eq("managed metadata OOM result", res, CUDA_ERROR_OUT_OF_MEMORY);
        check_eq("managed driver allocations", g_alloc_calls, 1);
        check_eq("managed rollback frees", g_free_calls, cases[i].has_free);
        if (cases[i].has_free) check_u64("managed rollback pointer", g_last_freed, allocated);
        check_eq("managed metadata leaks", leaked, 0);
        check_u64("managed rollback usage", g_usage[0], cases[i].expected_usage);
    }
}

int main(void) {
    allocated_list async_list = {0};
    int stream_tag = 0;
    int pool_tag = 0;
    int def_pool0_tag = 0;
    int def_pool1_tag = 0;
    int created_pool0_tag = 0;
    int created_host_tag = 0;
    int managed_def0_tag = 0;
    int managed_cur0_tag = 0;
    int host_def_tag = 0;
    int host_numa_tag = 0;

    void *stream_ptr = &stream_tag;
    void *pool_ptr = &pool_tag;
    void *def_pool0_ptr = &def_pool0_tag;
    void *def_pool1_ptr = &def_pool1_tag;
    void *created_pool0_ptr = &created_pool0_tag;
    void *created_host_ptr = &created_host_tag;
    void *managed_def0_ptr = &managed_def0_tag;
    void *managed_cur0_ptr = &managed_cur0_tag;
    void *host_def_ptr = &host_def_tag;
    void *host_numa_ptr = &host_numa_tag;

    log_utils_init();
    g_stream1 = stream_ptr;
    g_pool1 = pool_ptr;
    g_default_pool0 = def_pool0_ptr;
    g_default_pool1 = def_pool1_ptr;
    g_created_pool0 = created_pool0_ptr;
    g_created_host_pool = created_host_ptr;
    g_managed_def_pool0 = managed_def0_ptr;
    g_managed_cur_pool0 = managed_cur0_ptr;
    g_host_def_pool = host_def_ptr;
    g_host_numa_pool = host_numa_ptr;
    device_allocasync = &async_list;

    cuda_library_entry[OVERRIDE_cuDeviceGetCount].fn_ptr =
        stub_cuDeviceGetCount;
    cuda_library_entry[OVERRIDE_cuDeviceGetDefaultMemPool].fn_ptr =
        stub_cuDeviceGetDefaultMemPool;
    cuda_library_entry[OVERRIDE_cuMemGetDefaultMemPool].fn_ptr =
        stub_cuMemGetDefaultMemPool;
    cuda_library_entry[OVERRIDE_cuMemGetMemPool].fn_ptr = stub_cuMemGetMemPool;
    cuda_library_entry[OVERRIDE_cuMemPoolCreate].fn_ptr = stub_cuMemPoolCreate;
    cuda_library_entry[OVERRIDE_cuMemPoolDestroy].fn_ptr =
        stub_cuMemPoolDestroy;
    cuda_library_entry[OVERRIDE_cuStreamGetDevice].fn_ptr =
        stub_cuStreamGetDevice;
    cuda_library_entry[OVERRIDE_cuStreamGetCaptureInfo_v2].fn_ptr =
        stub_cuStreamGetCaptureInfo_v2;
    cuda_library_entry[OVERRIDE_cuMemAllocAsync].fn_ptr = stub_cuMemAllocAsync;
    cuda_library_entry[OVERRIDE_cuMemAllocFromPoolAsync].fn_ptr =
        stub_cuMemAllocFromPoolAsync;
    cuda_library_entry[OVERRIDE_cuMemFreeAsync].fn_ptr = stub_cuMemFreeAsync;
    cuda_library_entry[OVERRIDE_cuDeviceGetMemPool].fn_ptr =
        stub_cuDeviceGetMemPool;
    cuda_library_entry[OVERRIDE_cuMemPoolGetAttribute].fn_ptr =
        stub_cuMemPoolGetAttribute;
    cuda_library_entry[OVERRIDE_cuMemPoolTrimTo].fn_ptr = stub_cuMemPoolTrimTo;

    test_pool_owner_beats_stream_device(&async_list);
    test_partial_pool_refund(&async_list);
    test_pool_async_stream_device_and_no_context(&async_list);
    test_null_dptr_forwarded(&async_list);
    test_failure_paths_no_leaks(&async_list);
    test_sync_metadata_failure(&async_list);
    test_managed_rollback(&async_list);
    test_mixed_frees(&async_list);

    reset_state(&async_list);
    device_allocasync = NULL;
    if (failures != 0) {
        fprintf(stderr, "%d async alloc cleanup assertion(s) failed\n",
                failures);
        return 1;
    }
    puts("async alloc device and cleanup tests passed");
    return 0;
}
