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
 * 6. Freed memory a pool keeps under its release threshold stays charged
 *    until a trim, a lower threshold or the pool's destruction releases it,
 *    and a reservation that only fits without it trims the pool first, also
 *    across more pools than one pass trims.
 * 7. Memory reused from what a trimmed pool still holds is not charged
 *    again, though the pool's high watermark stays at its peak.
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
static uint64_t g_pool_reserved[MAX_SIM_POOLS];
static uint64_t g_pool_threshold[MAX_SIM_POOLS];
static atomic_int g_pool_destroyed[MAX_SIM_POOLS];
static atomic_int g_next_dyn_pool = 3;
static CUmemoryPool g_current_pool[2];
static int g_dynamic_pool_sim;
static CUmemoryPool g_flip_on_alloc_to;
/* If set, what GPU 0's default pool reserves once the next allocation from
 * it has grown it (after any trim admission makes). */
static uint64_t g_pool0_grows_to;
static int g_trim_calls;
static int g_trim_releases;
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
    /* With the default release threshold of 0, the pool holds what is live. */
    g_pool_reserved[idx] = g_pool_live[idx];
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
            g_pool_reserved[idx] = g_pool_live[idx];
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
    if (g_pool0_grows_to != 0) {
        g_pool_reserved[0] = g_pool0_grows_to;
        g_pool0_grows_to = 0;
    }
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
    if (g_pool0_grows_to != 0 && idx == 0) {
        g_pool_reserved[0] = g_pool0_grows_to;
        g_pool0_grows_to = 0;
    }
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

static int g_attr_calls;

static CUresult stub_cuMemPoolGetAttribute(CUmemoryPool pool,
                                           CUmemPool_attribute attr,
                                           void *value) {
    int idx = pool_index(pool);
    g_attr_calls++;
    if (idx < 0 || (g_dynamic_pool_sim && atomic_load(&g_pool_destroyed[idx]))) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    cuuint64_t v;
    if (attr == CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH) {
        v = g_pool_high[idx];
    } else if (attr == CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT) {
        v = g_pool_reserved[idx];
    } else if (attr == CU_MEMPOOL_ATTR_RELEASE_THRESHOLD) {
        v = g_pool_threshold[idx];
    } else {
        return CUDA_ERROR_INVALID_VALUE;
    }
    memcpy(value, &v, sizeof(v));
    return CUDA_SUCCESS;
}

static CUresult stub_cuMemPoolSetAttribute(CUmemoryPool pool,
                                           CUmemPool_attribute attr,
                                           void *value) {
    int idx = pool_index(pool);
    if (idx < 0 || attr != CU_MEMPOOL_ATTR_RELEASE_THRESHOLD) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    memcpy(&g_pool_threshold[idx], value, sizeof(g_pool_threshold[idx]));
    return CUDA_SUCCESS;
}

/* Releases unused reserved memory when g_trim_releases is set; the tests
 * keep g_pool_reserved at what the pool's live chunks use plus its cache. */

static CUresult stub_cuMemPoolTrimTo(CUmemoryPool pool, size_t keep) {
    int idx = pool_index(pool);
    if (idx < 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    g_trim_calls++;
    if (g_trim_releases) {
        uint64_t floor = g_pool_live[idx] > keep ? g_pool_live[idx] : keep;
        if (g_pool_reserved[idx] > floor) {
            g_pool_reserved[idx] = floor;
        }
    }
    return CUDA_SUCCESS;
}

static void reset_state(allocated_list *list) {
    memset(g_limit, 0, sizeof(g_limit));
    memset(g_pool_high, 0, sizeof(g_pool_high));
    memset(g_pool_reserved, 0, sizeof(g_pool_reserved));
    memset(g_pool_threshold, 0, sizeof(g_pool_threshold));
    g_pool0_grows_to = 0;
    g_trim_releases = 1;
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
    }
    /* The pools release what the last test freed. */
    cuMemPoolTrimTo(g_pool0_a, 0);
    cuMemPoolTrimTo(g_pool0_b, 0);
    cuMemPoolTrimTo(g_pool1_a, 0);
    g_trim_calls = 0;
    memset(g_usage, 0, sizeof(g_usage));
    if (list != NULL) {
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
    g_pool_high[0] = g_pool_reserved[0] = 60 * MIB;
    res = cuMemAllocAsync(&p0, 60 * MIB, g_stream0);
    check_eq("multi-gpu gpu0 alloc status", res, CUDA_SUCCESS);
    check_u64("multi-gpu gpu0 usage", g_usage[0], 60 * MIB);

    /* GPU 1 reserves 40 MiB (< 60 MiB): must still charge GPU 1. */
    g_pool_high[2] = g_pool_reserved[2] = 40 * MIB;
    res = cuMemAllocAsync(&p1a, 40 * MIB, g_stream1);
    check_eq("multi-gpu gpu1 alloc1 status", res, CUDA_SUCCESS);
    check_u64("multi-gpu gpu1 usage after alloc1", g_usage[1], 40 * MIB);

    /* GPU 1 reserves another 40 MiB (total 80 MiB <= 100 MiB). */
    g_pool_high[2] = g_pool_reserved[2] = 80 * MIB;
    res = cuMemAllocAsync(&p1b, 40 * MIB, g_stream1);
    check_eq("multi-gpu gpu1 alloc2 status", res, CUDA_SUCCESS);
    check_u64("multi-gpu gpu1 usage after alloc2", g_usage[1], 80 * MIB);

    /* Third 40 MiB on GPU 1 must hit OOM (80 + 40 > 100). */
    g_pool_high[2] = g_pool_reserved[2] = 120 * MIB;
    res = cuMemAllocAsync(&p1c, 40 * MIB, g_stream1);
    check_eq("multi-gpu gpu1 oom enforced", res, CUDA_ERROR_OUT_OF_MEMORY);
    check_u64("multi-gpu gpu1 usage unchanged on oom", g_usage[1], 80 * MIB);

    /* Freeing GPU 0 must not disturb GPU 1's usage or high-water state. */
    res = cuMemFreeAsync(p0, g_stream0);
    check_eq("multi-gpu gpu0 free status", res, CUDA_SUCCESS);
    check_eq("multi-gpu gpu0 trim", cuMemPoolTrimTo(g_pool0_a, 0), CUDA_SUCCESS);
    check_u64("multi-gpu gpu0 usage after free", g_usage[0], 0);
    check_u64("multi-gpu gpu1 usage intact", g_usage[1], 80 * MIB);

    /* Freeing GPU 1 allocations brings both GPUs and heap tracking to 0. */
    check_eq("multi-gpu gpu1 free1", cuMemFreeAsync(p1a, g_stream1),
             CUDA_SUCCESS);
    check_eq("multi-gpu gpu1 free2", cuMemFreeAsync(p1b, g_stream1),
             CUDA_SUCCESS);
    check_eq("multi-gpu gpu1 trim", cuMemPoolTrimTo(g_pool1_a, 0), CUDA_SUCCESS);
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
    g_pool_high[0] = g_pool_reserved[0] = 60 * MIB;
    res = cuMemAllocAsync(&pa, 60 * MIB, g_stream0);
    check_eq("same-gpu poolA alloc", res, CUDA_SUCCESS);
    check_u64("same-gpu usage after poolA", g_usage[0], 60 * MIB);

    /* Custom pool reserves 40 MiB (< 60 MiB) on GPU 0: must charge +40 MiB. */
    g_pool_high[1] = g_pool_reserved[1] = 40 * MIB;
    res = cuMemAllocFromPoolAsync(&pb1, 40 * MIB, custom_pool, g_stream0);
    check_eq("same-gpu poolB alloc1", res, CUDA_SUCCESS);
    check_u64("same-gpu usage after poolB alloc1", g_usage[0], 100 * MIB);

    /* Next 20 MiB on custom pool must be rejected (100 + 20 > 100). */
    g_pool_high[1] = g_pool_reserved[1] = 60 * MIB;
    res = cuMemAllocFromPoolAsync(&pb2, 20 * MIB, custom_pool, g_stream0);
    check_eq("same-gpu poolB oom enforced", res, CUDA_ERROR_OUT_OF_MEMORY);
    check_u64("same-gpu usage after poolB oom", g_usage[0], 100 * MIB);

    check_eq("same-gpu free poolA", cuMemFreeAsync(pa, g_stream0), CUDA_SUCCESS);
    check_eq("same-gpu trim poolA", cuMemPoolTrimTo(g_pool0_a, 0), CUDA_SUCCESS);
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
    g_pool_high[0] = g_pool_reserved[0] = 50 * MIB;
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

    /* Freeing both drops usage and releases pool state cleanly. p2 still
     * uses 20 MiB of the pool after p1 is freed. */
    g_free_result = CUDA_SUCCESS;
    check_eq("free p1", cuMemFreeAsync(p1, g_stream0), CUDA_SUCCESS);
    g_pool_live[0] = 20 * MIB;
    check_eq("trim after p1", cuMemPoolTrimTo(g_pool0_a, 0), CUDA_SUCCESS);
    check_u64("usage after p1 free", g_usage[0], 20 * MIB);
    g_pool_live[0] = 0;
    check_eq("free p2", cuMemFreeAsync(p2, g_stream0), CUDA_SUCCESS);
    check_eq("trim after p2", cuMemPoolTrimTo(g_pool0_a, 0), CUDA_SUCCESS);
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

/* The pool keeps freed memory up to its release threshold. */
static void test_retained_memory_stays_charged(allocated_list *list) {
    CUdeviceptr p1 = 0;
    CUdeviceptr p2 = 0;
    cuuint64_t threshold = UINT64_MAX;
    int leaked;

    reset_state(list);
    g_limit[0] = 100 * MIB;
    heap_track_begin(0);
    check_eq("retain set threshold",
             cuMemPoolSetAttribute(g_pool0_a, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &threshold),
             CUDA_SUCCESS);

    /* 60 MiB allocated and freed: the pool keeps it, so it stays charged. */
    g_pool_high[0] = g_pool_reserved[0] = g_pool_live[0] = 60 * MIB;
    check_eq("retain alloc", cuMemAllocAsync(&p1, 60 * MIB, g_stream0), CUDA_SUCCESS);
    g_pool_live[0] = 0;
    check_eq("retain free", cuMemFreeAsync(p1, g_stream0), CUDA_SUCCESS);
    check_u64("retained memory stays charged", g_usage[0], 60 * MIB);
    check_u64("retained memory in aggregate limit", list->limit, 60 * MIB);

    /* Reusing the kept memory charges nothing more. */
    g_pool_live[0] = 20 * MIB;
    check_eq("retain reuse alloc", cuMemAllocAsync(&p2, 20 * MIB, g_stream0), CUDA_SUCCESS);
    check_u64("reuse of kept memory not charged twice", g_usage[0], 60 * MIB);
    check_eq("reuse needs no trim", g_trim_calls, 0);

    /* 50 MiB more only fits without the kept memory: the idle 40 MiB is
     * trimmed and refunded first (the trim leaves the 20 MiB in use), and
     * the pool regrows to 70 MiB for the new chunk. */
    CUdeviceptr p3 = 0;
    g_pool_high[0] = g_pool0_grows_to = 70 * MIB;
    check_eq("retain trim-on-demand alloc", cuMemAllocAsync(&p3, 50 * MIB, g_stream0),
             CUDA_SUCCESS);
    check_eq("trim-on-demand trimmed once", g_trim_calls, 1);
    check_u64("trim-on-demand usage", g_usage[0], 70 * MIB);
    g_pool_reserved[0] = 70 * MIB;
    check_eq("retain free p3", cuMemFreeAsync(p3, g_stream0), CUDA_SUCCESS);
    check_u64("freed p3 kept", g_usage[0], 70 * MIB);

    /* A trim that releases nothing (the free has not run yet) leaves the
     * quota short, but the pool keeps 50 MiB of freed memory that is still
     * charged, and the driver serves 40 MiB from it on the same stream. */
    g_trim_releases = 0;
    CUdeviceptr p4 = 0;
    g_pool_live[0] = 60 * MIB;
    check_eq("untrimmed idle memory is reused",
             cuMemAllocAsync(&p4, 40 * MIB, g_stream0), CUDA_SUCCESS);
    check_u64("reused idle memory not charged again", g_usage[0], 70 * MIB);
    g_pool_live[0] = 20 * MIB;
    check_eq("retain free p4", cuMemFreeAsync(p4, g_stream0), CUDA_SUCCESS);
    check_u64("freed p4 kept", g_usage[0], 70 * MIB);

    /* Had the pool grown instead, past the quota, the allocation is undone
     * and refused, and the growth the pool keeps stays charged. */
    CUdeviceptr p5 = 0;
    g_pool_high[0] = g_pool_reserved[0] = 120 * MIB;
    check_eq("pool growth past quota refused",
             cuMemAllocAsync(&p5, 40 * MIB, g_stream0), CUDA_ERROR_OUT_OF_MEMORY);
    check_u64("pool growth past quota charged", g_usage[0], 120 * MIB);
    check_u64("pool growth past quota aggregate limit", list->limit, 120 * MIB);
    g_trim_releases = 1;

    /* An explicit trim refunds what the pool released, down to live chunks. */
    check_eq("user trim", cuMemPoolTrimTo(g_pool0_a, 0), CUDA_SUCCESS);
    check_u64("user trim refunds idle memory", g_usage[0], 20 * MIB);

    /* Lowering the threshold releases nothing until the next synchronization,
     * so the memory stays charged until a trim sees it released. */
    g_pool_live[0] = 0;
    check_eq("retain free p2", cuMemFreeAsync(p2, g_stream0), CUDA_SUCCESS);
    check_u64("freed p2 kept", g_usage[0], 20 * MIB);
    threshold = 5 * MIB;
    check_eq("lower threshold",
             cuMemPoolSetAttribute(g_pool0_a, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &threshold),
             CUDA_SUCCESS);
    check_u64("lower threshold refunds nothing before release", g_usage[0], 20 * MIB);
    g_pool_reserved[0] = 0;
    check_eq("zero threshold trim", cuMemPoolTrimTo(g_pool0_a, 0), CUDA_SUCCESS);
    check_u64("zero threshold refunds all", g_usage[0], 0);
    check_u64("zero threshold aggregate limit", list->limit, 0);

    leaked = heap_track_end();
    check_eq("retain lifecycle heap leaks", leaked, 0);
}

/* Freed memory stays charged until the pool releases it, whatever the
 * threshold, and destroying a pool refunds what it kept. */
static void test_retained_threshold_and_destroy(allocated_list *list) {
    CUmemPoolProps props = {0};
    CUmemoryPool custom_pool = NULL;
    CUdeviceptr p = 0;
    cuuint64_t threshold = 25 * MIB;
    int leaked;

    reset_state(list);
    g_limit[0] = 100 * MIB;
    props.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
    props.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    props.location.id = 0;
    heap_track_begin(0);
    check_eq("destroy custom pool create", cuMemPoolCreate(&custom_pool, &props), CUDA_SUCCESS);
    check_eq("destroy set threshold",
             cuMemPoolSetAttribute(custom_pool, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &threshold),
             CUDA_SUCCESS);
    g_pool_high[1] = g_pool_reserved[1] = 60 * MIB;
    check_eq("destroy alloc", cuMemAllocFromPoolAsync(&p, 60 * MIB, custom_pool, g_stream0),
             CUDA_SUCCESS);
    check_eq("destroy free", cuMemFreeAsync(p, g_stream0), CUDA_SUCCESS);
    check_u64("freed memory kept until released", g_usage[0], 60 * MIB);
    check_eq("destroy pool", cuMemPoolDestroy(custom_pool), CUDA_SUCCESS);
    check_u64("destroy refunds kept memory", g_usage[0], 0);
    check_u64("destroy aggregate limit", list->limit, 0);
    leaked = heap_track_end();
    check_eq("destroy heap leaks", leaked, 0);
}

/* The threshold is no cap: freed memory between live blocks stays in the
 * pool, so it stays charged without a trim, and other memory cannot use it. */
static void test_free_keeps_fragmented_memory(allocated_list *list) {
    CUdeviceptr p1 = 0, p2 = 0;
    graph_charge_entry *g = NULL;

    reset_state(list);
    g_limit[0] = 100 * MIB;
    g_pool_threshold[0] = 10 * MIB;
    g_pool_high[0] = g_pool_reserved[0] = g_pool_live[0] = 30 * MIB;
    check_eq("fragment alloc 1", cuMemAllocAsync(&p1, 30 * MIB, g_stream0), CUDA_SUCCESS);
    g_pool_high[0] = g_pool_reserved[0] = g_pool_live[0] = 60 * MIB;
    check_eq("fragment alloc 2", cuMemAllocAsync(&p2, 30 * MIB, g_stream0), CUDA_SUCCESS);
    g_pool_live[0] = 30 * MIB;
    check_eq("fragment free 1", cuMemFreeAsync(p1, g_stream0), CUDA_SUCCESS);
    check_u64("free keeps what the pool holds", g_usage[0], 60 * MIB);
    check_u64("free keeps aggregate limit", list->limit, 60 * MIB);
    g_trim_releases = 0;
    check_eq("fragment blocks other memory",
             graph_alloc_begin((CUgraph)0x78, 0, 50 * MIB, 1, 1, &g) != 0, 1);
    check_u64("refusal keeps the charge", g_usage[0], 60 * MIB);
    g_trim_releases = 1;
    g_pool_live[0] = 0;
    check_eq("fragment free 2", cuMemFreeAsync(p2, g_stream0), CUDA_SUCCESS);
    check_eq("fragment final trim", cuMemPoolTrimTo(g_pool0_a, 0), CUDA_SUCCESS);
    check_u64("final trim refunds all", g_usage[0], 0);
}

/* A synchronization lets the driver release freed memory past the threshold,
 * so the charge drops to what the pool still holds. */
static void test_sync_refunds_released_memory(allocated_list *list) {
    CUdeviceptr p = 0;

    reset_state(list);
    g_limit[0] = 100 * MIB;
    g_pool_threshold[0] = 32 * MIB;
    g_pool_high[0] = g_pool_reserved[0] = g_pool_live[0] = 64 * MIB;
    check_eq("sync alloc", cuMemAllocAsync(&p, 64 * MIB, g_stream0), CUDA_SUCCESS);
    g_pool_live[0] = 0;
    check_eq("sync free", cuMemFreeAsync(p, g_stream0), CUDA_SUCCESS);
    check_u64("free before sync stays charged", g_usage[0], 64 * MIB);
    g_pool_reserved[0] = 32 * MIB;
    async_pool_limit_synced();
    check_u64("sync refunds released memory", g_usage[0], 32 * MIB);
    check_u64("sync aggregate limit", list->limit, 32 * MIB);
    check_eq("sync does not trim", g_trim_calls, 0);
    g_pool_reserved[0] = 0;
    check_eq("sync final trim", cuMemPoolTrimTo(g_pool0_a, 0), CUDA_SUCCESS);
    check_u64("sync final trim refunds all", g_usage[0], 0);
}

/* A failed attribute query keeps the charge: the pool may still hold it. */
static void test_retained_unknown(allocated_list *list) {
    CUdeviceptr p = 0;

    reset_state(list);
    g_limit[0] = 100 * MIB;
    g_pool_threshold[0] = UINT64_MAX;
    g_pool_high[0] = g_pool_reserved[0] = 30 * MIB;
    check_eq("unknown alloc", cuMemAllocAsync(&p, 30 * MIB, g_stream0), CUDA_SUCCESS);
    cuda_library_entry[OVERRIDE_cuMemPoolGetAttribute].fn_ptr = NULL;
    check_eq("unknown free", cuMemFreeAsync(p, g_stream0), CUDA_SUCCESS);
    cuda_library_entry[OVERRIDE_cuMemPoolGetAttribute].fn_ptr = stub_cuMemPoolGetAttribute;
    check_u64("unknown keeps the charge", g_usage[0], 30 * MIB);
    g_pool_reserved[0] = 0;
    check_eq("unknown then trim", cuMemPoolTrimTo(g_pool0_a, 0), CUDA_SUCCESS);
    check_u64("seen release refunds", g_usage[0], 0);
}

/* A request larger than the idle memory a pool keeps reserves only the rest,
 * when the trim cannot release it (its free has not run yet). */
static void test_partial_reuse(allocated_list *list) {
    CUdeviceptr a = 0;
    CUdeviceptr b = 0;

    reset_state(list);
    g_limit[0] = 100 * MIB;
    g_pool_threshold[0] = UINT64_MAX;
    g_pool_high[0] = g_pool_reserved[0] = g_pool_live[0] = 60 * MIB;
    check_eq("partial alloc a", cuMemAllocAsync(&a, 60 * MIB, g_stream0), CUDA_SUCCESS);
    g_pool_live[0] = 0;
    check_eq("partial free a", cuMemFreeAsync(a, g_stream0), CUDA_SUCCESS);
    g_trim_releases = 0;
    g_pool_high[0] = g_pool_reserved[0] = g_pool0_grows_to = g_pool_live[0] = 70 * MIB;
    check_eq("partial reuse alloc", cuMemAllocAsync(&b, 70 * MIB, g_stream0), CUDA_SUCCESS);
    check_u64("partial reuse charges the growth", g_usage[0], 70 * MIB);
    g_trim_releases = 1;
    g_pool_live[0] = 0;
    check_eq("partial free b", cuMemFreeAsync(b, g_stream0), CUDA_SUCCESS);
    g_pool_reserved[0] = 0;
    check_eq("partial trim", cuMemPoolTrimTo(g_pool0_a, 0), CUDA_SUCCESS);
    check_u64("partial trim refunds all", g_usage[0], 0);
}

/* A chunk freed after its pool was destroyed does not query the pool. */
static void test_free_after_pool_destroy(allocated_list *list) {
    CUmemPoolProps props = {0};
    CUmemoryPool pool = NULL;
    CUdeviceptr p = 0;

    reset_state(list);
    g_limit[0] = 100 * MIB;
    props.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
    props.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    check_eq("gone pool create", cuMemPoolCreate(&pool, &props), CUDA_SUCCESS);
    g_pool_high[1] = g_pool_reserved[1] = g_pool_live[1] = 40 * MIB;
    check_eq("gone pool alloc", cuMemAllocFromPoolAsync(&p, 40 * MIB, pool, g_stream0),
             CUDA_SUCCESS);
    check_eq("gone pool destroy", cuMemPoolDestroy(pool), CUDA_SUCCESS);
    g_attr_calls = 0;
    check_eq("gone pool free", cuMemFreeAsync(p, g_stream0), CUDA_SUCCESS);
    check_eq("gone pool not queried", g_attr_calls, 0);
    check_u64("gone pool free refunds", g_usage[0], 0);
}

/* A free refunds at most its own chunk, also after the threshold was lowered
 * below what the pool keeps; and a chunk past the quota that cannot be freed back goes to the
 * caller, still charged. */
static void test_retained_edge_cases(allocated_list *list) {
    CUdeviceptr a = 0;
    CUdeviceptr b = 0;
    cuuint64_t threshold = 5 * MIB;

    reset_state(list);
    g_limit[0] = 100 * MIB;
    g_pool_threshold[0] = UINT64_MAX;
    g_pool_high[0] = g_pool_reserved[0] = g_pool_live[0] = 30 * MIB;
    check_eq("edge alloc a", cuMemAllocAsync(&a, 30 * MIB, g_stream0), CUDA_SUCCESS);
    g_pool_high[0] = g_pool_reserved[0] = g_pool_live[0] = 60 * MIB;
    check_eq("edge alloc b", cuMemAllocAsync(&b, 30 * MIB, g_stream0), CUDA_SUCCESS);
    g_pool_live[0] = 30 * MIB;
    check_eq("edge free a", cuMemFreeAsync(a, g_stream0), CUDA_SUCCESS);
    check_u64("edge a kept", g_usage[0], 60 * MIB);
    check_eq("edge lower threshold",
             cuMemPoolSetAttribute(g_pool0_a, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &threshold),
             CUDA_SUCCESS);
    check_u64("edge lower threshold refunds nothing", g_usage[0], 60 * MIB);
    g_pool_live[0] = 0;
    check_eq("edge free b", cuMemFreeAsync(b, g_stream0), CUDA_SUCCESS);
    check_u64("free keeps what the pool holds", g_usage[0], 60 * MIB);

    cuda_library_entry[OVERRIDE_cuMemPoolGetAttribute].fn_ptr = NULL;
    check_eq("edge trim unknown", cuMemPoolTrimTo(g_pool0_a, 0), CUDA_SUCCESS);
    cuda_library_entry[OVERRIDE_cuMemPoolGetAttribute].fn_ptr = stub_cuMemPoolGetAttribute;
    check_u64("unseen trim keeps the charge", g_usage[0], 60 * MIB);

    check_eq("edge trim seen", cuMemPoolTrimTo(g_pool0_a, 0), CUDA_SUCCESS);
    check_u64("seen trim refunds", g_usage[0], 0);

    /* 80 MiB freed into the pool and kept; a 40 MiB allocation that cannot
     * be trimmed for grows the pool by 40 MiB past the quota, and its free
     * back fails. */
    CUdeviceptr c = 0;
    CUdeviceptr d = 0;
    g_pool_threshold[0] = UINT64_MAX;
    g_pool_high[0] = g_pool_reserved[0] = g_pool_live[0] = 80 * MIB;
    check_eq("edge alloc c", cuMemAllocAsync(&c, 80 * MIB, g_stream0), CUDA_SUCCESS);
    g_pool_live[0] = 0;
    check_eq("edge free c", cuMemFreeAsync(c, g_stream0), CUDA_SUCCESS);
    check_u64("edge c kept", g_usage[0], 80 * MIB);
    g_trim_releases = 0;
    g_pool_high[0] = g_pool_reserved[0] = 120 * MIB;
    g_pool_live[0] = 40 * MIB;
    g_free_result = CUDA_ERROR_UNKNOWN;
    check_eq("unfreeable chunk goes to the caller",
             cuMemAllocAsync(&d, 40 * MIB, g_stream0), CUDA_SUCCESS);
    check_u64("unfreeable chunk stays charged", g_usage[0], 120 * MIB);
    g_free_result = CUDA_SUCCESS;
    g_trim_releases = 1;
    g_pool_live[0] = 0;
    check_eq("edge free d", cuMemFreeAsync(d, g_stream0), CUDA_SUCCESS);
    g_pool_reserved[0] = 0;
    check_eq("edge final trim", cuMemPoolTrimTo(g_pool0_a, 0), CUDA_SUCCESS);
    check_u64("edge all refunded", g_usage[0], 0);
    check_u64("edge aggregate limit", list->limit, 0);
}

/* A graph allocation is admitted against the quota too, so freed memory a
 * pool keeps is trimmed to make room for it. */
static void test_retained_trimmed_for_graph(allocated_list *list) {
    CUdeviceptr p = 0;
    graph_charge_entry *g = NULL;

    reset_state(list);
    g_limit[0] = 100 * MIB;
    g_pool_threshold[0] = UINT64_MAX;
    g_pool_high[0] = g_pool_reserved[0] = g_pool_live[0] = 80 * MIB;
    check_eq("graph retain alloc", cuMemAllocAsync(&p, 80 * MIB, g_stream0), CUDA_SUCCESS);
    g_pool_live[0] = 0;
    check_eq("graph retain free", cuMemFreeAsync(p, g_stream0), CUDA_SUCCESS);
    check_u64("graph retain kept", g_usage[0], 80 * MIB);
    check_eq("graph alloc trims kept memory",
             graph_alloc_begin((CUgraph)0x77, 0, 30 * MIB, 1, 1, &g), CUDA_SUCCESS);
    check_eq("graph alloc trimmed once", g_trim_calls, 1);
    check_u64("graph alloc charged after trim", g_usage[0], 30 * MIB);
    graph_alloc_end(g, 0, CUDA_ERROR_UNKNOWN);
    check_u64("graph alloc rolled back", g_usage[0], 0);
}

/* The driver grows a pool by whole blocks: a small allocation from a new
 * pool reserves a full block, which is charged. */
static void test_pool_block_charged(allocated_list *list) {
    CUmemPoolProps props = {0};
    CUmemoryPool pool_b = NULL;
    CUdeviceptr pa = 0, pb = 0, pc = 0;

    reset_state(list);
    g_limit[0] = 80 * MIB;
    props.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
    props.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    check_eq("block poolB create", cuMemPoolCreate(&pool_b, &props), CUDA_SUCCESS);
    /* Blocks in use, which a trim cannot release. */
    g_pool_reserved[0] = g_pool_reserved[1] = 32 * MIB;
    g_pool_live[0] = g_pool_live[1] = 32 * MIB;
    check_eq("block poolA alloc", cuMemAllocFromPoolAsync(&pa, 4096, g_pool0_a, g_stream0),
             CUDA_SUCCESS);
    check_eq("block poolB alloc", cuMemAllocFromPoolAsync(&pb, 4096, pool_b, g_stream0),
             CUDA_SUCCESS);
    check_u64("each pool's block charged", g_usage[0], 64 * MIB);
    /* A second block for poolA does not fit in the quota. */
    g_pool_reserved[0] = g_pool_live[0] = 64 * MIB;
    check_eq("block past quota refused",
             cuMemAllocFromPoolAsync(&pc, 4096, g_pool0_a, g_stream0),
             CUDA_ERROR_OUT_OF_MEMORY);
}

/* A new pool's block that does not fit is made room for by trimming
 * another pool's idle memory, not refused. */
static void test_pool_block_trims_idle(allocated_list *list) {
    CUdeviceptr pa = 0, pb = 0;

    reset_state(list);
    g_limit[0] = 80 * MIB;
    g_pool_threshold[0] = UINT64_MAX;
    g_pool_high[0] = g_pool_reserved[0] = g_pool_live[0] = 60 * MIB;
    check_eq("idle poolA alloc", cuMemAllocFromPoolAsync(&pa, 60 * MIB, g_pool0_a, g_stream0),
             CUDA_SUCCESS);
    g_pool_live[0] = 0;
    check_eq("idle poolA free", cuMemFreeAsync(pa, g_stream0), CUDA_SUCCESS);
    check_u64("idle poolA kept", g_usage[0], 60 * MIB);
    /* poolB grows by a 32 MiB block in use, which a trim cannot release. */
    g_pool_reserved[1] = g_pool_live[1] = 32 * MIB;
    check_eq("poolB block fits after trim",
             cuMemAllocFromPoolAsync(&pb, 4096, g_pool0_b, g_stream0), CUDA_SUCCESS);
    check_eq("idle poolA trimmed", g_trim_calls > 0, 1);
    check_u64("only poolB's block charged", g_usage[0], 32 * MIB);
}

/* After a trim the pool's high watermark stays at its peak: memory reused
 * from what the pool still holds is not charged again. */
static void test_reuse_below_watermark(allocated_list *list) {
    CUdeviceptr a = 0;
    CUdeviceptr b = 0;
    CUdeviceptr c = 0;

    reset_state(list);
    g_limit[0] = 200 * MIB;
    g_pool_threshold[0] = UINT64_MAX;
    g_pool_high[0] = g_pool_reserved[0] = g_pool_live[0] = 60 * MIB;
    check_eq("watermark alloc a", cuMemAllocAsync(&a, 60 * MIB, g_stream0), CUDA_SUCCESS);
    g_pool_high[0] = g_pool_reserved[0] = g_pool_live[0] = 100 * MIB;
    check_eq("watermark alloc b", cuMemAllocAsync(&b, 40 * MIB, g_stream0), CUDA_SUCCESS);
    g_pool_live[0] = 0;
    check_eq("watermark free a", cuMemFreeAsync(a, g_stream0), CUDA_SUCCESS);
    check_eq("watermark free b", cuMemFreeAsync(b, g_stream0), CUDA_SUCCESS);
    check_u64("watermark kept", g_usage[0], 100 * MIB);
    check_eq("watermark trim", cuMemPoolTrimTo(g_pool0_a, 60 * MIB), CUDA_SUCCESS);
    check_u64("watermark trim refunds", g_usage[0], 60 * MIB);
    g_pool_live[0] = 20 * MIB;
    check_eq("watermark reuse", cuMemAllocAsync(&c, 20 * MIB, g_stream0), CUDA_SUCCESS);
    check_u64("reuse below watermark not charged", g_usage[0], 60 * MIB);
    g_pool_live[0] = 0;
    check_eq("watermark free c", cuMemFreeAsync(c, g_stream0), CUDA_SUCCESS);
    check_eq("watermark final trim", cuMemPoolTrimTo(g_pool0_a, 0), CUDA_SUCCESS);
    check_u64("watermark all refunded", g_usage[0], 0);
    check_u64("watermark aggregate limit", list->limit, 0);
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
    cuda_library_entry[OVERRIDE_cuMemPoolSetAttribute].fn_ptr =
        stub_cuMemPoolSetAttribute;
    cuda_library_entry[OVERRIDE_cuMemPoolTrimTo].fn_ptr = stub_cuMemPoolTrimTo;

    test_multi_gpu_independent_high_water(&async_list);
    test_same_gpu_two_pools_independent(&async_list);
    test_same_pool_cache_reuse(&async_list);
    test_prealloc_oom_before_driver(&async_list);
    test_retained_memory_stays_charged(&async_list);
    test_retained_threshold_and_destroy(&async_list);
    test_retained_unknown(&async_list);
    test_free_keeps_fragmented_memory(&async_list);
    test_sync_refunds_released_memory(&async_list);
    test_partial_reuse(&async_list);
    test_free_after_pool_destroy(&async_list);
    test_retained_trimmed_for_graph(&async_list);
    test_pool_block_charged(&async_list);
    test_pool_block_trims_idle(&async_list);
    test_retained_edge_cases(&async_list);
    test_reuse_below_watermark(&async_list);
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
