/*
 * Copyright 2026 Project-HAMi Authors.
 *
 * GPU-free regression test for per-(device, pool) async high-water accounting.
 *
 * Verifies that:
 * 1. A higher reserved high-water mark on GPU 0's pool does not suppress
 *    charging or quota enforcement on GPU 1's pool.
 * 2. Two independent pools on the same GPU each charge their own high-water
 *    increments without masking each other.
 * 3. Freeing an allocation from one pool does not corrupt another pool's
 *    high-water balance, and deferred cuMemPoolDestroy cleans up cleanly.
 * 4. Reusing cached memory within the same pool (unchanged high-water mark)
 *    still avoids double-charging.
 * 5. Pre-allocation OOM fails before touching the driver with zero heap leaks,
 *    and full alloc/free/destroy lifecycles leave zero heap leaks.
 */
#include <inttypes.h>
#include <pthread.h>
#include <stdatomic.h>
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

static CUstream g_stream0;
static CUstream g_stream1;
static CUmemoryPool g_pool0_a;
static CUmemoryPool g_pool0_b;
static CUmemoryPool g_pool1_a;

#define MAX_SIM_POOLS 1024
static uint64_t g_pool_high[MAX_SIM_POOLS];
static uint64_t g_pool_live[MAX_SIM_POOLS];
static atomic_int g_pool_destroyed[MAX_SIM_POOLS];
static atomic_int g_next_dyn_pool = 3;
static CUmemoryPool g_current_pool[2];
static int g_dynamic_pool_sim;
static CUmemoryPool g_flip_on_alloc_to;
static int g_alloc_calls;
static CUresult g_free_result = CUDA_SUCCESS;
static CUdeviceptr g_next_ptr = 0x8000ULL;

#define MAX_SIM_CHUNKS 256
static struct {
    CUdeviceptr ptr;
    int pool_idx;
    size_t size;
} g_sim_chunks[MAX_SIM_CHUNKS];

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
    check_eq("add_gpu_device_memory_usage pid", pid, getpid());
    check_eq("add_gpu_device_memory_usage type", type, 2);
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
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
        failures++;
        return -1;
    }
    if (g_usage[dev] >= usage) {
        g_usage[dev] -= usage;
    } else {
        fprintf(stderr, "FAIL rm underflow dev=%d\n", dev);
        failures++;
        g_usage[dev] = 0;
    }
    return 0;
}

CUresult cuCtxGetDevice(CUdevice *device) {
    if (device != NULL) {
        *device = 0;
    }
    return CUDA_SUCCESS;
}

static CUresult stub_cuDeviceGetCount(int *count) {
    *count = 2;
    return CUDA_SUCCESS;
}

static CUresult stub_cuStreamGetDevice(CUstream stream, CUdevice *dev) {
    if (stream == g_stream0) {
        *dev = 0;
        return CUDA_SUCCESS;
    }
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
    (void)stream;
    (void)deps;
    (void)num_deps;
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

static CUresult stub_cuDeviceGetDefaultMemPool(CUmemoryPool *pool,
                                               CUdevice dev) {
    if (dev == 0) {
        *pool = g_pool0_a;
        return CUDA_SUCCESS;
    }
    if (dev == 1) {
        *pool = g_pool1_a;
        return CUDA_SUCCESS;
    }
    return CUDA_ERROR_INVALID_DEVICE;
}

static CUresult stub_cuDeviceGetMemPool(CUmemoryPool *pool, CUdevice dev) {
    if (dev >= 0 && dev < 2 && g_current_pool[dev] != NULL) {
        *pool = g_current_pool[dev];
        return CUDA_SUCCESS;
    }
    return stub_cuDeviceGetDefaultMemPool(pool, dev);
}

static CUresult stub_cuDeviceSetMemPool(CUdevice dev, CUmemoryPool pool) {
    if (dev < 0 || dev >= 2 || pool == NULL) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    g_current_pool[dev] = pool;
    return CUDA_SUCCESS;
}

static int pool_index(CUmemoryPool pool);

static CUresult stub_cuMemPoolCreate(CUmemoryPool *pool,
                                     const CUmemPoolProps *props) {
    (void)props;
    if (!g_dynamic_pool_sim) {
        *pool = g_pool0_b;
        return CUDA_SUCCESS;
    }
    int idx = atomic_fetch_add(&g_next_dyn_pool, 1);
    if (idx >= MAX_SIM_POOLS) {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    atomic_store(&g_pool_destroyed[idx], 0);
    *pool = (CUmemoryPool)(uintptr_t)(0x10000ULL + (uintptr_t)idx);
    return CUDA_SUCCESS;
}

static CUresult stub_cuMemPoolDestroy(CUmemoryPool pool) {
    int idx = pool_index(pool);
    if (pool == NULL || pool == g_pool0_a || pool == g_pool1_a || idx < 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (g_dynamic_pool_sim) {
        if (atomic_exchange(&g_pool_destroyed[idx], 1) != 0) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        if (g_current_pool[0] == pool) {
            g_current_pool[0] = g_pool0_a;
        }
    }
    return CUDA_SUCCESS;
}

static int pool_index(CUmemoryPool pool) {
    if (pool == g_pool0_a) {
        return 0;
    }
    if (pool == g_pool0_b) {
        return 1;
    }
    if (pool == g_pool1_a) {
        return 2;
    }
    uintptr_t raw = (uintptr_t)pool;
    if (raw >= 0x10003ULL && raw < 0x10000ULL + MAX_SIM_POOLS) {
        return (int)(raw - 0x10000ULL);
    }
    return -1;
}

static void sim_record_alloc(CUdeviceptr ptr, CUmemoryPool pool, size_t bytesize) {
    int idx = pool_index(pool);
    if (!g_dynamic_pool_sim || idx < 0) {
        return;
    }
    g_pool_live[idx] += bytesize;
    if (g_pool_live[idx] > g_pool_high[idx]) {
        g_pool_high[idx] = g_pool_live[idx];
    }
    for (int i = 0; i < MAX_SIM_CHUNKS; i++) {
        if (g_sim_chunks[i].ptr == 0) {
            g_sim_chunks[i].ptr = ptr;
            g_sim_chunks[i].pool_idx = idx;
            g_sim_chunks[i].size = bytesize;
            return;
        }
    }
}

static void sim_record_free(CUdeviceptr ptr) {
    if (!g_dynamic_pool_sim) {
        return;
    }
    for (int i = 0; i < MAX_SIM_CHUNKS; i++) {
        if (g_sim_chunks[i].ptr == ptr) {
            int idx = g_sim_chunks[i].pool_idx;
            if (g_pool_live[idx] >= g_sim_chunks[i].size) {
                g_pool_live[idx] -= g_sim_chunks[i].size;
            }
            g_sim_chunks[i].ptr = 0;
            return;
        }
    }
}

static CUresult stub_cuMemAllocAsync(CUdeviceptr *dptr, size_t bytesize,
                                     CUstream stream) {
    CUdevice dev = (stream == g_stream1) ? 1 : 0;
    CUmemoryPool pool = NULL;
    stub_cuDeviceGetMemPool(&pool, dev);
    g_alloc_calls++;
    *dptr = ++g_next_ptr;
    sim_record_alloc(*dptr, pool, bytesize);
    if (g_flip_on_alloc_to != NULL) {
        g_current_pool[dev] = g_flip_on_alloc_to;
    }
    return CUDA_SUCCESS;
}

static CUresult stub_cuMemAllocFromPoolAsync(CUdeviceptr *dptr, size_t bytesize,
                                             CUmemoryPool pool,
                                             CUstream stream) {
    int idx = pool_index(pool);
    if (g_dynamic_pool_sim && (idx < 0 || atomic_load(&g_pool_destroyed[idx]))) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    CUdevice dev = (stream == g_stream1) ? 1 : 0;
    g_alloc_calls++;
    *dptr = ++g_next_ptr;
    sim_record_alloc(*dptr, pool, bytesize);
    if (g_flip_on_alloc_to != NULL) {
        g_current_pool[dev] = g_flip_on_alloc_to;
    }
    return CUDA_SUCCESS;
}

static CUresult stub_cuMemFreeAsync(CUdeviceptr dptr, CUstream stream) {
    (void)stream;
    if (g_free_result == CUDA_SUCCESS) {
        sim_record_free(dptr);
    }
    return g_free_result;
}

static CUresult stub_cuMemPoolGetAttribute(CUmemoryPool pool,
                                           CUmemPool_attribute attr,
                                           void *value) {
    (void)attr;
    int idx = pool_index(pool);
    if (idx < 0 || (g_dynamic_pool_sim && atomic_load(&g_pool_destroyed[idx]))) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    cuuint64_t high = g_pool_high[idx];
    memcpy(value, &high, sizeof(high));
    return CUDA_SUCCESS;
}

static void reset_state(allocated_list *list) {
    memset(g_usage, 0, sizeof(g_usage));
    memset(g_limit, 0, sizeof(g_limit));
    memset(g_pool_high, 0, sizeof(g_pool_high));
    memset(g_pool_live, 0, sizeof(g_pool_live));
    for (int i = 0; i < MAX_SIM_POOLS; i++) {
        atomic_store(&g_pool_destroyed[i], 0);
    }
    atomic_store(&g_next_dyn_pool, 3);
    memset(g_sim_chunks, 0, sizeof(g_sim_chunks));
    g_current_pool[0] = g_pool0_a;
    g_current_pool[1] = g_pool1_a;
    g_dynamic_pool_sim = 0;
    g_flip_on_alloc_to = NULL;
    g_alloc_calls = 0;
    g_free_result = CUDA_SUCCESS;
    if (list != NULL) {
        while (list->head != NULL) {
            CUdeviceptr ptr = list->head->entry->address;
            cuMemFreeAsync(ptr, g_stream0);
        }
        free(list->buckets);
        LIST_INIT(list);
    }
}

static void test_multi_gpu_independent_high_water(allocated_list *list) {
    CUdeviceptr p0 = 0;
    CUdeviceptr p1a = 0;
    CUdeviceptr p1b = 0;
    CUdeviceptr p1c = 0;
    CUresult res;
    int leaked;

    reset_state(list);
    g_limit[0] = 100 * MIB;
    g_limit[1] = 100 * MIB;

    heap_track_begin(0);

    /* GPU 0 reserves 60 MiB first. */
    g_pool_high[0] = 60 * MIB;
    res = cuMemAllocAsync(&p0, 60 * MIB, g_stream0);
    check_eq("multi-gpu gpu0 alloc status", res, CUDA_SUCCESS);
    check_u64("multi-gpu gpu0 usage", g_usage[0], 60 * MIB);

    /* GPU 1 reserves 40 MiB (< 60 MiB): must still charge GPU 1. */
    g_pool_high[2] = 40 * MIB;
    res = cuMemAllocAsync(&p1a, 40 * MIB, g_stream1);
    check_eq("multi-gpu gpu1 alloc1 status", res, CUDA_SUCCESS);
    check_u64("multi-gpu gpu1 usage after alloc1", g_usage[1], 40 * MIB);

    /* GPU 1 reserves another 40 MiB (total 80 MiB <= 100 MiB). */
    g_pool_high[2] = 80 * MIB;
    res = cuMemAllocAsync(&p1b, 40 * MIB, g_stream1);
    check_eq("multi-gpu gpu1 alloc2 status", res, CUDA_SUCCESS);
    check_u64("multi-gpu gpu1 usage after alloc2", g_usage[1], 80 * MIB);

    /* Third 40 MiB on GPU 1 must hit OOM (80 + 40 > 100). */
    g_pool_high[2] = 120 * MIB;
    res = cuMemAllocAsync(&p1c, 40 * MIB, g_stream1);
    check_eq("multi-gpu gpu1 oom enforced", res, CUDA_ERROR_OUT_OF_MEMORY);
    check_u64("multi-gpu gpu1 usage unchanged on oom", g_usage[1], 80 * MIB);

    /* Freeing GPU 0 must not disturb GPU 1's usage or high-water state. */
    res = cuMemFreeAsync(p0, g_stream0);
    check_eq("multi-gpu gpu0 free status", res, CUDA_SUCCESS);
    check_u64("multi-gpu gpu0 usage after free", g_usage[0], 0);
    check_u64("multi-gpu gpu1 usage intact", g_usage[1], 80 * MIB);

    /* Freeing GPU 1 allocations brings both GPUs and heap tracking to 0. */
    check_eq("multi-gpu gpu1 free1", cuMemFreeAsync(p1a, g_stream1),
             CUDA_SUCCESS);
    check_eq("multi-gpu gpu1 free2", cuMemFreeAsync(p1b, g_stream1),
             CUDA_SUCCESS);
    check_u64("multi-gpu gpu1 usage after frees", g_usage[1], 0);
    check_u64("multi-gpu aggregate limit zero", list->limit, 0);

    leaked = heap_track_end();
    check_eq("multi-gpu lifecycle heap leaks", leaked, 0);
}

static void test_same_gpu_two_pools_independent(allocated_list *list) {
    CUmemPoolProps props = {0};
    CUmemoryPool custom_pool = NULL;
    CUdeviceptr pa = 0;
    CUdeviceptr pb1 = 0;
    CUdeviceptr pb2 = 0;
    CUresult res;
    int leaked;

    reset_state(list);
    g_limit[0] = 100 * MIB;
    props.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
    props.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    props.location.id = 0;

    heap_track_begin(0);
    check_eq("same-gpu custom pool create",
             cuMemPoolCreate(&custom_pool, &props), CUDA_SUCCESS);

    /* Default pool reserves 60 MiB on GPU 0. */
    g_pool_high[0] = 60 * MIB;
    res = cuMemAllocAsync(&pa, 60 * MIB, g_stream0);
    check_eq("same-gpu poolA alloc", res, CUDA_SUCCESS);
    check_u64("same-gpu usage after poolA", g_usage[0], 60 * MIB);

    /* Custom pool reserves 40 MiB (< 60 MiB) on GPU 0: must charge +40 MiB. */
    g_pool_high[1] = 40 * MIB;
    res = cuMemAllocFromPoolAsync(&pb1, 40 * MIB, custom_pool, g_stream0);
    check_eq("same-gpu poolB alloc1", res, CUDA_SUCCESS);
    check_u64("same-gpu usage after poolB alloc1", g_usage[0], 100 * MIB);

    /* Next 20 MiB on custom pool must be rejected (100 + 20 > 100). */
    g_pool_high[1] = 60 * MIB;
    res = cuMemAllocFromPoolAsync(&pb2, 20 * MIB, custom_pool, g_stream0);
    check_eq("same-gpu poolB oom enforced", res, CUDA_ERROR_OUT_OF_MEMORY);
    check_u64("same-gpu usage after poolB oom", g_usage[0], 100 * MIB);

    check_eq("same-gpu free poolA", cuMemFreeAsync(pa, g_stream0), CUDA_SUCCESS);
    check_u64("same-gpu usage after free poolA", g_usage[0], 40 * MIB);
    /* Destroy custom_pool while pb1 is still live (CUDA defers destruction):
     * freeing pb1 afterwards must still refund GPU 0 and leak zero heap. */
    check_eq("same-gpu deferred custom pool destroy",
             cuMemPoolDestroy(custom_pool), CUDA_SUCCESS);
    check_eq("same-gpu free poolB after destroy", cuMemFreeAsync(pb1, g_stream0),
             CUDA_SUCCESS);
    check_u64("same-gpu usage after free poolB", g_usage[0], 0);

    leaked = heap_track_end();
    check_eq("same-gpu two-pool lifecycle heap leaks", leaked, 0);
}

static void test_same_pool_cache_reuse(allocated_list *list) {
    CUdeviceptr p1 = 0;
    CUdeviceptr p2 = 0;
    CUresult res;
    int leaked;

    reset_state(list);
    g_limit[0] = 100 * MIB;

    heap_track_begin(0);
    /* First 50 MiB raises pool high-water to 50 MiB. */
    g_pool_high[0] = 50 * MIB;
    check_eq("cache-reuse alloc1", cuMemAllocAsync(&p1, 50 * MIB, g_stream0),
             CUDA_SUCCESS);
    check_u64("cache-reuse usage1", g_usage[0], 50 * MIB);

    /* Second 20 MiB reuses already-reserved slabs (high-water stays 50 MiB). */
    res = cuMemAllocAsync(&p2, 20 * MIB, g_stream0);
    check_eq("cache-reuse alloc2", res, CUDA_SUCCESS);
    check_u64("cache-reuse usage unchanged", g_usage[0], 50 * MIB);

    /* Rejected cuMemFreeAsync must preserve both device and per-pool charges. */
    g_free_result = CUDA_ERROR_INVALID_CONTEXT;
    res = cuMemFreeAsync(p1, g_stream0);
    check_eq("rejected free returns error", res, CUDA_ERROR_INVALID_CONTEXT);
    check_u64("rejected free preserves usage", g_usage[0], 50 * MIB);
    check_u64("rejected free preserves aggregate limit", list->limit, 50 * MIB);

    /* Freeing both drops usage and releases pool state cleanly. */
    g_free_result = CUDA_SUCCESS;
    check_eq("free p1", cuMemFreeAsync(p1, g_stream0), CUDA_SUCCESS);
    check_u64("usage after p1 free", g_usage[0], 0);
    check_eq("free p2", cuMemFreeAsync(p2, g_stream0), CUDA_SUCCESS);
    check_u64("usage after p2 free", g_usage[0], 0);

    leaked = heap_track_end();
    check_eq("cache-reuse lifecycle heap leaks", leaked, 0);
}

static void test_prealloc_oom_before_driver(allocated_list *list) {
    CUdeviceptr ptr = 0xcafeULL;
    CUresult res;
    int leaked;
    int fail_at;

    /* Inject malloc failures at positions 1..3 (entry, inner, pool state). */
    for (fail_at = 1; fail_at <= 3; fail_at++) {
        reset_state(list);
        g_limit[0] = 100 * MIB;
        g_pool_high[0] = 16 * MIB;
        ptr = 0xcafeULL;
        heap_track_begin(fail_at);
        res = cuMemAllocAsync(&ptr, 16 * MIB, g_stream0);
        leaked = heap_track_end();
        check_eq("prealloc oom async status", res, CUDA_ERROR_OUT_OF_MEMORY);
        check_eq("prealloc oom async driver calls", g_alloc_calls, 0);
        check_eq("prealloc oom async heap leaks", leaked, 0);
        check_u64("prealloc oom async ptr untouched", ptr, 0xcafeULL);

        reset_state(list);
        g_limit[0] = 100 * MIB;
        g_pool_high[0] = 16 * MIB;
        ptr = 0xcafeULL;
        heap_track_begin(fail_at);
        res = cuMemAllocFromPoolAsync(&ptr, 16 * MIB, g_pool0_a, g_stream0);
        leaked = heap_track_end();
        check_eq("prealloc oom pool-async status", res,
                 CUDA_ERROR_OUT_OF_MEMORY);
        check_eq("prealloc oom pool-async driver calls", g_alloc_calls, 0);
        check_eq("prealloc oom pool-async heap leaks", leaked, 0);
        check_u64("prealloc oom pool-async ptr untouched", ptr, 0xcafeULL);
    }
}

static atomic_int g_stop_flipper;

static void *pool_flipper_worker(void *arg) {
    int with_destroy = arg != NULL;
    CUmemPoolProps props = {0};
    props.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
    props.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    props.location.id = 0;
    int toggle = 0;
    while (!atomic_load(&g_stop_flipper)) {
        if (with_destroy) {
            CUmemoryPool created = NULL;
            if (cuMemPoolCreate(&created, &props) == CUDA_SUCCESS) {
                cuDeviceSetMemPool(0, created);
                cuMemPoolDestroy(created);
            } else {
                cuDeviceSetMemPool(0, toggle ? g_pool0_a : g_pool0_b);
                toggle ^= 1;
            }
        } else {
            cuDeviceSetMemPool(0, toggle ? g_pool0_a : g_pool0_b);
            toggle ^= 1;
        }
    }
    return NULL;
}

static void run_concurrent_pool_switch_case(allocated_list *list, int fallback_only,
                                            int with_destroy) {
    const size_t chunk = 32 * MIB;
    CUdeviceptr ptrs[16];
    int live = 0;
    pthread_t th;

    reset_state(list);
    g_limit[0] = 128 * MIB;
    g_dynamic_pool_sim = 1;
    if (fallback_only) {
        cuda_library_entry[OVERRIDE_cuMemAllocFromPoolAsync].fn_ptr = NULL;
    }
    atomic_store(&g_stop_flipper, 0);
    int rc = pthread_create(&th, NULL, pool_flipper_worker,
                            with_destroy ? &with_destroy : NULL);
    check_eq("pthread_create flipper", rc, 0);
    if (rc != 0) {
        if (fallback_only) {
            cuda_library_entry[OVERRIDE_cuMemAllocFromPoolAsync].fn_ptr =
                stub_cuMemAllocFromPoolAsync;
        }
        return;
    }

    for (int round = 0; round < 400; round++) {
        CUdeviceptr p = 0;
        CUresult res = cuMemAllocAsync(&p, chunk, g_stream0);
        if (res == CUDA_SUCCESS) {
            if (live >= 4) {
                fprintf(stderr, "FAIL concurrent pool switch bypassed 128 MiB limit: live=%d\n",
                        live + 1);
                failures++;
                cuMemFreeAsync(p, g_stream0);
                break;
            }
            ptrs[live++] = p;
        } else {
            check_eq("concurrent pool switch oom code", res, CUDA_ERROR_OUT_OF_MEMORY);
            for (int i = 0; i < live; i++) {
                check_eq("concurrent pool switch free",
                         cuMemFreeAsync(ptrs[i], g_stream0), CUDA_SUCCESS);
            }
            live = 0;
            /* Simulate pool high-water reset between bursts once all chunks are freed. */
            cuDeviceSetMemPool(0, g_pool0_a);
            g_pool_high[0] = 0;
            g_pool_high[1] = 0;
        }
    }

    atomic_store(&g_stop_flipper, 1);
    pthread_join(th, NULL);
    if (fallback_only) {
        cuda_library_entry[OVERRIDE_cuMemAllocFromPoolAsync].fn_ptr =
            stub_cuMemAllocFromPoolAsync;
    }
    for (int i = 0; i < live; i++) {
        check_eq("concurrent pool switch drain free",
                 cuMemFreeAsync(ptrs[i], g_stream0), CUDA_SUCCESS);
    }
    check_u64("concurrent pool switch final usage", g_usage[0], 0);
    check_u64("concurrent pool switch final limit", list->limit, 0);
}

static void test_pool_switch_binding_and_concurrency(allocated_list *list) {
    CUdeviceptr p1 = 0;
    CUdeviceptr p2 = 0;
    CUresult res;
    int leaked;

    /* 1. Missing cuDeviceSetMemPool / cuMemPoolDestroy entries return
     * NOT_SUPPORTED safely. */
    reset_state(list);
    cuda_library_entry[OVERRIDE_cuDeviceSetMemPool].fn_ptr = NULL;
    check_eq("missing cuDeviceSetMemPool entry",
             cuDeviceSetMemPool(0, g_pool0_b), CUDA_ERROR_NOT_SUPPORTED);
    cuda_library_entry[OVERRIDE_cuDeviceSetMemPool].fn_ptr =
        stub_cuDeviceSetMemPool;

    cuda_library_entry[OVERRIDE_cuMemPoolDestroy].fn_ptr = NULL;
    check_eq("missing cuMemPoolDestroy entry",
             cuMemPoolDestroy(g_pool0_b), CUDA_ERROR_NOT_SUPPORTED);
    cuda_library_entry[OVERRIDE_cuMemPoolDestroy].fn_ptr =
        stub_cuMemPoolDestroy;

    /* 2. Even if an unhooked call flips the device's current pool to an empty
     * pool mid-allocation, add_chunk_async charges and records the pre-resolved
     * pool from which the chunk was actually allocated. */
    reset_state(list);
    g_limit[0] = 128 * MIB;
    g_dynamic_pool_sim = 1;
    g_current_pool[0] = g_pool0_a;
    g_flip_on_alloc_to = g_pool0_b;

    heap_track_begin(0);
    res = cuMemAllocAsync(&p1, 80 * MIB, g_stream0);
    g_flip_on_alloc_to = NULL;
    check_eq("mid-alloc flip alloc1 status", res, CUDA_SUCCESS);
    check_u64("mid-alloc flip poolA charged 80 MiB", g_usage[0], 80 * MIB);
    check_eq("mid-alloc flip current pool became poolB",
             g_current_pool[0] == g_pool0_b, 1);

    /* Current pool is now poolB: another 80 MiB must hit the 128 MiB limit. */
    res = cuMemAllocAsync(&p2, 80 * MIB, g_stream0);
    check_eq("mid-alloc flip quota enforced on poolB",
             res, CUDA_ERROR_OUT_OF_MEMORY);
    check_u64("mid-alloc flip usage still 80 MiB", g_usage[0], 80 * MIB);

    check_eq("mid-alloc flip free p1", cuMemFreeAsync(p1, g_stream0), CUDA_SUCCESS);
    check_u64("mid-alloc flip usage refunded", g_usage[0], 0);
    leaked = heap_track_end();
    check_eq("mid-alloc flip heap leaks", leaked, 0);

    /* 3. Multi-threaded cuMemAllocAsync vs cuDeviceSetMemPool / cuMemPoolDestroy
     * race (direct pool-bound path, mutex-serialized fallback, and concurrent
     * active-pool retirement). */
    run_concurrent_pool_switch_case(list, 0, 0);
    run_concurrent_pool_switch_case(list, 1, 0);
    run_concurrent_pool_switch_case(list, 0, 1);
}

int main(void) {
    allocated_list async_list = {0};
    int s0_tag = 0;
    int s1_tag = 0;
    int p0a_tag = 0;
    int p0b_tag = 0;
    int p1a_tag = 0;

    void *s0_ptr = &s0_tag;
    void *s1_ptr = &s1_tag;
    void *p0a_ptr = &p0a_tag;
    void *p0b_ptr = &p0b_tag;
    void *p1a_ptr = &p1a_tag;

    log_utils_init();
    g_stream0 = s0_ptr;
    g_stream1 = s1_ptr;
    g_pool0_a = p0a_ptr;
    g_pool0_b = p0b_ptr;
    g_pool1_a = p1a_ptr;
    device_allocasync = &async_list;

    cuda_library_entry[OVERRIDE_cuDeviceGetCount].fn_ptr =
        stub_cuDeviceGetCount;
    cuda_library_entry[OVERRIDE_cuStreamGetDevice].fn_ptr =
        stub_cuStreamGetDevice;
    cuda_library_entry[OVERRIDE_cuStreamGetCaptureInfo_v2].fn_ptr =
        stub_cuStreamGetCaptureInfo_v2;
    cuda_library_entry[OVERRIDE_cuDeviceGetDefaultMemPool].fn_ptr =
        stub_cuDeviceGetDefaultMemPool;
    cuda_library_entry[OVERRIDE_cuDeviceGetMemPool].fn_ptr =
        stub_cuDeviceGetMemPool;
    cuda_library_entry[OVERRIDE_cuDeviceSetMemPool].fn_ptr =
        stub_cuDeviceSetMemPool;
    cuda_library_entry[OVERRIDE_cuMemPoolCreate].fn_ptr = stub_cuMemPoolCreate;
    cuda_library_entry[OVERRIDE_cuMemPoolDestroy].fn_ptr =
        stub_cuMemPoolDestroy;
    cuda_library_entry[OVERRIDE_cuMemAllocAsync].fn_ptr = stub_cuMemAllocAsync;
    cuda_library_entry[OVERRIDE_cuMemAllocFromPoolAsync].fn_ptr =
        stub_cuMemAllocFromPoolAsync;
    cuda_library_entry[OVERRIDE_cuMemFreeAsync].fn_ptr = stub_cuMemFreeAsync;
    cuda_library_entry[OVERRIDE_cuMemPoolGetAttribute].fn_ptr =
        stub_cuMemPoolGetAttribute;

    test_multi_gpu_independent_high_water(&async_list);
    test_same_gpu_two_pools_independent(&async_list);
    test_same_pool_cache_reuse(&async_list);
    test_prealloc_oom_before_driver(&async_list);
    test_pool_switch_binding_and_concurrency(&async_list);

    reset_state(&async_list);
    device_allocasync = NULL;
    if (failures != 0) {
        fprintf(stderr, "%d async pool-limit assertion(s) failed\n", failures);
        return 1;
    }
    puts("per-pool async high-water accounting tests passed");
    return 0;
}
