// Copyright 2026 The HAMi Authors.
/*
 * GPU-free unit test for CUDA module VRAM accounting (#400):
 * - cuModuleLoad / cuModuleLoadData / cuModuleLoadDataEx / cuModuleLoadFatBinary
 * - Concurrent data allocation cancellation during NVML delta sampling
 * - Quota admission failure (OOM) rollback via native cuModuleUnload
 * - cuModuleUnload charge release
 * - Context teardown cleanup (cuCtxDestroy_v2, cuDevicePrimaryCtxRelease_v2,
 *   cuDevicePrimaryCtxReset_v2)
 * - Fork child reset without perturbing parent shared-region accounting
 * - Cancelled stream/context sync still completes post-sync bookkeeping
 * - cuCtxSetLimit stack reservations: charge, refund, over-quota rollback
 */
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/wait.h>
#include <unistd.h>

#include "allocator/allocator.h"
#include "include/hostpid_broker.h"
#include "include/libcuda_hook.h"
#include "include/nvml_prefix.h"
#include <nvml.h>  // NOLINT(build/include_order)
#include "include/libvgpu.h"
#include "include/utils.h"
#include "multiprocess/multiprocess_memory_limit.h"

void allocator_init(void);

#define MIB (UINT64_C(1) << 20)
#define TEST_DEV 0

#define REQUIRE(cond)                                                          \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            return 1;                                                          \
        }                                                                      \
    } while (0)

cuda_entry_t cuda_library_entry[CUDA_ENTRY_END];

/* The refusal counter looks the GPU up by UUID; fail the lookup so it
 * uses cuda_to_nvml_map(). */
CUresult cuDeviceGet(CUdevice *device, int ordinal) {
    (void)device; (void)ordinal;
    return CUDA_ERROR_NOT_SUPPORTED;
}
CUresult cuDeviceGetUuid(CUuuid *uuid, CUdevice dev) {
    (void)uuid; (void)dev;
    return CUDA_ERROR_NOT_SUPPORTED;
}
nvmlReturn_t nvmlDeviceGetHandleByUUID(const char *uuid, nvmlDevice_t *device) {
    (void)uuid; (void)device;
    return NVML_ERROR_NOT_SUPPORTED;
}
nvmlReturn_t nvmlDeviceGetIndex(nvmlDevice_t device, unsigned int *index) {
    (void)device; (void)index;
    return NVML_ERROR_NOT_SUPPORTED;
}


void rate_limiter(int64_t grids, int64_t blocks, CUstream stream) {
    (void)stream;
    (void)grids;
    (void)blocks;
}

static _Atomic int ensure_hostpid_calls;

void ensure_hostpid(void) {
    ensure_hostpid_calls++;
    shrreg_proc_slot_t *slot = find_proc_by_hostpid(getpid());
    if (slot != NULL) {
        atomic_store_explicit(&slot->hostpid, getpid(), memory_order_release);
    }
}

void size_primary_context_lazily(int cudadev) {
    (void)cudadev;
}

int driver_admission_enabled(void) {
    return 0;
}

int driver_admission_acquire(hostpid_driver_admission_operation_t operation) {
    (void)operation;
    return -1;
}

void driver_admission_release(int *lease_fd) {
    *lease_fd = -1;
}

void driver_admission_cleanup(void *lease_fd) {
    driver_admission_release(lease_fd);
}

unsigned int cuda_to_nvml_map(unsigned int cudadev) {
    return cudadev;
}

static const char *g_cache_path;

/* Allocations refused by the memory limit on a device, read from the cache. */
static uint64_t limit_refusals(int dev) {
    uint64_t value = UINT64_MAX;
    int fd = open(g_cache_path, O_RDONLY);

    if (fd >= 0) {
        off_t off = (off_t)(offsetof(shared_region_t, limit_refusals) + dev * sizeof(uint64_t));
        if (pread(fd, &value, sizeof(value), off) != (ssize_t)sizeof(value))
            value = UINT64_MAX;
        close(fd);
    }
    return value;
}

typedef struct {
    uintptr_t handle;
    size_t size;
    int live;
} fake_module_t;

static fake_module_t fake_modules[64];
static uintptr_t next_mod_handle = 0x1000;
static _Atomic uint64_t fake_nvml_used;
static int nvml_sample_calls;
static int fail_next_nvml_sample;
/* NVML still shows what a destroyed context held until one sample later. */
static int nvml_lag_ctx_free;
static uint64_t nvml_lagged_free;

/* Linked with --wrap=malloc: the code under test sees malloc_fail_in-th
 * allocation from now fail, so every allocation failure point can be hit. */
void *__real_malloc(size_t size);
static _Atomic int malloc_fail_in;
void *__wrap_malloc(size_t size) {
    if (atomic_load(&malloc_fail_in) > 0 && atomic_fetch_sub(&malloc_fail_in, 1) == 1) {
        return NULL;
    }
    return __real_malloc(size);
}
void *__real_calloc(size_t n, size_t size);
void *__wrap_calloc(size_t n, size_t size) {
    if (atomic_load(&malloc_fail_in) > 0 && atomic_fetch_sub(&malloc_fail_in, 1) == 1) {
        return NULL;
    }
    return __real_calloc(n, size);
}
static size_t next_module_size;
static size_t concurrent_data_alloc_during_load;
static size_t spawn_inflight_during_load;
static size_t spawn_graph_launch_during_load;
static CUdeviceptr spawn_async_free_during_load;
static size_t fake_pool_reserved_high;
static uintptr_t next_async_ptr = 0x500000;
static pthread_t midload_worker;
static int midload_worker_active;
static pthread_mutex_t inflight_gate = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t inflight_cond = PTHREAD_COND_INITIALIZER;
static int inflight_reserved;
static int stream_sync_entered;
static int stream_sync_hold;
static int graph_launch_entered;
static int async_free_entered;
static int cancel_worker_ready;
static int sync_during_native_load;
static size_t graph_launch_nvml_bytes;
static int unload_calls;
static int shrreg_wait_armed;
static int shrreg_wait_entered;
static int canceled_sync_done;
static int gates_usable;
static int post_load_hold_mem_op;
static int post_load_mem_op_ready;
static int post_load_mem_op_held;
static int post_load_mem_op_release;
static int post_load_admit_wait;
static int post_load_nvml_calls;
static int post_load_admit_armed;
static int post_load_admit_locked;
static int native_load_sleep_us;
static void *(*during_load)(void *);  /* run in another thread inside the native load */
static int during_load_ok;            /* it was through before the load ended */
static int sync_releases_pool;
/* Pool current-backing reads fail until the next library load starts. */
static int fail_pool_snapshot_until_load;
/* Fail the next N pool current-backing reads (one sample_outside_pools call
 * makes up to three), so only that sampling call falls back to raw. */
static int fail_pool_snapshot_reads;
static int fake_capturing;
static cuuint64_t fake_capture_id;
static CUgraph fake_capture_graph;
static size_t fake_graph_reserved;
static CUdeviceptr fake_graph_alloc_ptr;
static size_t fake_graph_alloc_size;
static int b3_pause_in_refresh;
static int b3_in_refresh;
static int b6_pause_in_trim;
static int b6_in_trim;
static int spawn_end_capture_during_load;
#if CUDA_VERSION >= 13000
static int spawn_child_move_during_load;
static CUgraph child_move_parent;
static CUgraph child_move_child;
#endif

static void *inflight_reservation_worker(void *arg) {
    size_t alloc_size = *(const size_t *)arg;
    memory_op_enter();
    if (reserve_device_memory(TEST_DEV, alloc_size) != 0) {
        memory_op_leave();
        pthread_mutex_lock(&inflight_gate);
        inflight_reserved = -1;
        pthread_cond_broadcast(&inflight_cond);
        pthread_mutex_unlock(&inflight_gate);
        return (void *)(uintptr_t)1;
    }
    pthread_mutex_lock(&inflight_gate);
    inflight_reserved = 1;
    pthread_cond_broadcast(&inflight_cond);
    pthread_mutex_unlock(&inflight_gate);

    usleep(20000);
    fake_nvml_used += alloc_size;
    memory_op_leave();
    return NULL;
}

static void *blocked_stream_sync_worker(void *arg) {
    (void)arg;
    if (cuStreamSynchronize((CUstream)(uintptr_t)0x1) != CUDA_SUCCESS) {
        return (void *)(uintptr_t)1;
    }
    return NULL;
}

static void *peer_sync_during_load_worker(void *arg) {
    (void)arg;
    if (cuStreamSynchronize((CUstream)(uintptr_t)0x2) != CUDA_SUCCESS) {
        return (void *)(uintptr_t)1;
    }
    if (cuCtxSynchronize() != CUDA_SUCCESS) {
        return (void *)(uintptr_t)2;
    }
    return NULL;
}

static void *midload_graph_launch_worker(void *arg) {
    (void)arg;
    pthread_mutex_lock(&inflight_gate);
    graph_launch_entered = 1;
    pthread_cond_broadcast(&inflight_cond);
    pthread_mutex_unlock(&inflight_gate);
    if (cuGraphLaunch((CUgraphExec)(uintptr_t)0x99,
                      (CUstream)(uintptr_t)0x1) != CUDA_SUCCESS) {
        return (void *)(uintptr_t)1;
    }
    return NULL;
}

static void *midload_async_free_worker(void *arg) {
    CUdeviceptr ptr = *(const CUdeviceptr *)arg;
    pthread_mutex_lock(&inflight_gate);
    async_free_entered = 1;
    pthread_cond_broadcast(&inflight_cond);
    pthread_mutex_unlock(&inflight_gate);
    if (free_raw_async(ptr, (CUstream)(uintptr_t)0x1) != CUDA_SUCCESS) {
        return (void *)(uintptr_t)1;
    }
    return NULL;
}

static void *blocked_mem_op_worker(void *arg) {
    (void)arg;
    pthread_mutex_lock(&inflight_gate);
    cancel_worker_ready = 1;
    pthread_cond_broadcast(&inflight_cond);
    pthread_mutex_unlock(&inflight_gate);
    memory_op_enter();
    memory_op_leave();
    return NULL;
}

static void *blocked_mod_graph_worker(void *arg) {
    (void)arg;
    pthread_mutex_lock(&inflight_gate);
    cancel_worker_ready = 1;
    pthread_cond_broadcast(&inflight_cond);
    pthread_mutex_unlock(&inflight_gate);
    module_graph_enter();
    module_graph_leave();
    return NULL;
}

/* Called from stubs that run inside graph_synchronized() with graph_mutex held.
 * When armed, it blocks on the shared-region semaphore, which is where a real
 * graph refund waits, so a cancel lands inside the post-sync bookkeeping. */
static void maybe_wait_on_shrreg(void) {
    pthread_mutex_lock(&inflight_gate);
    int armed = shrreg_wait_armed;
    shrreg_wait_armed = 0;
    if (armed) {
        shrreg_wait_entered = 1;
        pthread_cond_broadcast(&inflight_cond);
    }
    pthread_mutex_unlock(&inflight_gate);
    if (armed) {
        lock_shrreg();
        unlock_shrreg();
    }
}

static void *canceled_stream_sync_worker(void *arg) {
    (void)arg;
    if (cuStreamSynchronize((CUstream)(uintptr_t)0x3) == CUDA_SUCCESS) {
        canceled_sync_done = 1;
    }
    pthread_testcancel();
    return NULL;
}

static void *canceled_ctx_sync_worker(void *arg) {
    (void)arg;
    if (cuCtxSynchronize() == CUDA_SUCCESS) {
        canceled_sync_done = 1;
    }
    pthread_testcancel();
    return NULL;
}

/* The native graph launch runs inside the module graph gate. */
static void *canceled_graph_launch_worker(void *arg) {
    (void)arg;
    if (cuGraphLaunch((CUgraphExec)(uintptr_t)0x77, (CUstream)(uintptr_t)0x5) ==
        CUDA_SUCCESS) {
        canceled_sync_done = 1;
    }
    pthread_testcancel();
    return NULL;
}

/* Native stream destroy runs with graph_mutex held and no gate. */
static void *canceled_stream_destroy_worker(void *arg) {
    (void)arg;
    if (cuStreamDestroy_v2((CUstream)(uintptr_t)0x6) == CUDA_SUCCESS) {
        canceled_sync_done = 1;
    }
    pthread_testcancel();
    return NULL;
}

/* Takes graph_mutex and both sides of the memory op and module graph gates. */
static void *gate_probe_worker(void *arg) {
    (void)arg;
    (void)graph_sync_begin();
    memory_sampling_enter();
    memory_sampling_leave();
    memory_op_enter();
    memory_op_leave();
    module_graph_quiesce_enter();
    module_graph_quiesce_leave();
    pthread_mutex_lock(&inflight_gate);
    gates_usable = 1;
    pthread_cond_broadcast(&inflight_cond);
    pthread_mutex_unlock(&inflight_gate);
    return NULL;
}

static CUcontext current_ctx;
static CUcontext primary_ctx = (CUcontext)(uintptr_t)0xabc0;
static cuuint64_t primary_ctx_gen = 10;
static int primary_refcount;
/* Contexts made with cuCtxCreate that are still alive. */
static CUcontext fake_created_ctxs[96];
static uintptr_t next_ctx_handle = 0x9000;

/* The fake driver backs each stack byte per thread with 1 KiB of device
 * memory, as if 1024 threads were resident, per context; destroying a
 * context frees its stack. */
#define FAKE_STACK_CTXS 4
static CUcontext fake_stack_ctx[FAKE_STACK_CTXS];
static size_t fake_stack_val[FAKE_STACK_CTXS];
static size_t fake_stack_none;

static size_t *fake_stack_slot(CUcontext ctx) {
    for (int i = 0; i < FAKE_STACK_CTXS; i++) {
        if (fake_stack_ctx[i] == ctx) {
            return &fake_stack_val[i];
        }
    }
    for (int i = 0; i < FAKE_STACK_CTXS; i++) {
        if (fake_stack_ctx[i] == NULL) {
            fake_stack_ctx[i] = ctx;
            fake_stack_val[i] = 0;
            return &fake_stack_val[i];
        }
    }
    return &fake_stack_none;
}
#define fake_stack_limit (*fake_stack_slot(current_ctx))

/* Process memory samples taken so far, the first (1-based) that fails, and
 * how many fail from there (0 means one). */
static int nvml_samples;
static int nvml_fail_sample;
static int nvml_fail_count;
/* Runs once, right after the next sample is taken. */
static void (*after_next_sample)(void);

int get_process_gpu_memory(pid_t hostpid, int cudadev, uint64_t *used) {
    if (hostpid != getpid() || cudadev != TEST_DEV || used == NULL) {
        return -1;
    }
    if (fail_next_nvml_sample) {
        fail_next_nvml_sample = 0;
        return -1;
    }
    ++nvml_samples;
    if (nvml_fail_sample > 0 && nvml_samples >= nvml_fail_sample &&
        nvml_samples < nvml_fail_sample + (nvml_fail_count > 0 ? nvml_fail_count : 1)) {
        return -1;
    }
    *used = fake_nvml_used;
    if (after_next_sample != NULL) {
        void (*hook)(void) = after_next_sample;
        after_next_sample = NULL;
        hook();
    }
    if (nvml_lagged_free > 0) {
        fake_nvml_used -= nvml_lagged_free;
        nvml_lagged_free = 0;
    }
#if CUDA_VERSION >= 12000
    nvml_sample_calls++;
#endif
    pthread_mutex_lock(&inflight_gate);
    if (post_load_admit_wait) {
        post_load_nvml_calls++;
        if (post_load_nvml_calls == 2) {
            post_load_admit_armed = 1;
            pthread_cond_broadcast(&inflight_cond);
            while (!post_load_admit_locked) {
                pthread_cond_wait(&inflight_cond, &inflight_gate);
            }
        }
    }
    pthread_mutex_unlock(&inflight_gate);
    return 0;
}

/* Run an empty context teardown after the lock is taken and before the
 * baseline sample, as one that finished while this call waited for it. */
static int fake_teardown_before_baseline;

static CUresult stub_ctx_get_current(CUcontext *pctx) {
    if (fake_teardown_before_baseline) {
        fake_teardown_before_baseline = 0;
        module_teardown_begin();
        module_teardown_end();
    }
    *pctx = current_ctx;
    return CUDA_SUCCESS;
}

static CUresult stub_ctx_get_device(CUdevice *dev) {
    if (current_ctx == NULL) {
        return CUDA_ERROR_INVALID_CONTEXT;
    }
    *dev = TEST_DEV;
    return CUDA_SUCCESS;
}

static CUresult stub_ctx_get_id(CUcontext ctx, cuuint64_t *ctx_id) {
    if (ctx == NULL) {
        return CUDA_ERROR_INVALID_CONTEXT;
    }
    maybe_wait_on_shrreg();
    if (ctx == primary_ctx) {
        *ctx_id = primary_ctx_gen;
    } else {
        *ctx_id = (cuuint64_t)(uintptr_t)ctx;
    }
    return CUDA_SUCCESS;
}

static void *midload_end_capture_worker(void *arg) {
    (void)arg;
    CUgraph out = NULL;
    pthread_mutex_lock(&inflight_gate);
    cancel_worker_ready = 1;
    pthread_cond_broadcast(&inflight_cond);
    pthread_mutex_unlock(&inflight_gate);
    (void)cuStreamEndCapture((CUstream)(uintptr_t)0x1, &out);
    return NULL;
}

#if CUDA_VERSION >= 13000
static void *midload_child_move_worker(void *arg) {
    (void)arg;
    CUgraphNode node = NULL;
    CUgraphNodeParams params;
    memset(&params, 0, sizeof(params));
    params.type = CU_GRAPH_NODE_TYPE_GRAPH;
    params.graph.graph = child_move_child;
    params.graph.ownership = CU_GRAPH_CHILD_GRAPH_OWNERSHIP_MOVE;
    pthread_mutex_lock(&inflight_gate);
    cancel_worker_ready = 1;
    pthread_cond_broadcast(&inflight_cond);
    pthread_mutex_unlock(&inflight_gate);
    if (cuGraphAddNode(&node, child_move_parent, NULL, 0, &params) !=
        CUDA_SUCCESS) {
        return (void *)(uintptr_t)1;
    }
    return NULL;
}
#endif

static CUresult alloc_fake_module(CUmodule *module) {
    if (concurrent_data_alloc_during_load > 0) {
        add_gpu_device_memory_usage(getpid(), TEST_DEV,
                                    concurrent_data_alloc_during_load, 2);
        fake_nvml_used += concurrent_data_alloc_during_load;
    }
    if (spawn_inflight_during_load > 0) {
        pthread_mutex_lock(&inflight_gate);
        inflight_reserved = 0;
        pthread_mutex_unlock(&inflight_gate);
        if (pthread_create(&midload_worker, NULL, inflight_reservation_worker,
                           &spawn_inflight_during_load) != 0) {
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        midload_worker_active = 1;
        pthread_mutex_lock(&inflight_gate);
        while (!inflight_reserved) {
            pthread_cond_wait(&inflight_cond, &inflight_gate);
        }
        int resv = inflight_reserved;
        pthread_mutex_unlock(&inflight_gate);
        if (resv < 0) {
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
    }
    if (spawn_graph_launch_during_load > 0) {
        pthread_mutex_lock(&inflight_gate);
        graph_launch_entered = 0;
        pthread_mutex_unlock(&inflight_gate);
        graph_launch_nvml_bytes = spawn_graph_launch_during_load;
        if (pthread_create(&midload_worker, NULL, midload_graph_launch_worker,
                           NULL) != 0) {
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        midload_worker_active = 1;
        pthread_mutex_lock(&inflight_gate);
        while (!graph_launch_entered) {
            pthread_cond_wait(&inflight_cond, &inflight_gate);
        }
        pthread_mutex_unlock(&inflight_gate);
        usleep(20000);
    }
    if (spawn_async_free_during_load != 0) {
        pthread_mutex_lock(&inflight_gate);
        async_free_entered = 0;
        pthread_mutex_unlock(&inflight_gate);
        if (pthread_create(&midload_worker, NULL, midload_async_free_worker,
                           &spawn_async_free_during_load) != 0) {
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        midload_worker_active = 1;
        pthread_mutex_lock(&inflight_gate);
        while (!async_free_entered) {
            pthread_cond_wait(&inflight_cond, &inflight_gate);
        }
        pthread_mutex_unlock(&inflight_gate);
        usleep(20000);
    }
    if (sync_during_native_load) {
        if (cuStreamSynchronize((CUstream)(uintptr_t)0x2) != CUDA_SUCCESS ||
            cuCtxSynchronize() != CUDA_SUCCESS) {
            return CUDA_ERROR_UNKNOWN;
        }
        pthread_t peer;
        void *peer_ret = NULL;
        if (pthread_create(&peer, NULL, peer_sync_during_load_worker, NULL) != 0) {
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        if (pthread_join(peer, &peer_ret) != 0 || peer_ret != NULL) {
            return CUDA_ERROR_UNKNOWN;
        }
    }
    if (spawn_end_capture_during_load) {
        pthread_mutex_lock(&inflight_gate);
        cancel_worker_ready = 0;
        pthread_mutex_unlock(&inflight_gate);
        if (pthread_create(&midload_worker, NULL, midload_end_capture_worker,
                           NULL) != 0) {
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        midload_worker_active = 1;
        pthread_mutex_lock(&inflight_gate);
        while (!cancel_worker_ready) {
            pthread_cond_wait(&inflight_cond, &inflight_gate);
        }
        pthread_mutex_unlock(&inflight_gate);
        usleep(30000);
    }
#if CUDA_VERSION >= 13000
    if (spawn_child_move_during_load) {
        pthread_mutex_lock(&inflight_gate);
        cancel_worker_ready = 0;
        pthread_mutex_unlock(&inflight_gate);
        if (pthread_create(&midload_worker, NULL, midload_child_move_worker,
                           NULL) != 0) {
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        midload_worker_active = 1;
        pthread_mutex_lock(&inflight_gate);
        while (!cancel_worker_ready) {
            pthread_cond_wait(&inflight_cond, &inflight_gate);
        }
        pthread_mutex_unlock(&inflight_gate);
        usleep(30000);
    }
#endif
    if (native_load_sleep_us > 0) {
        usleep((useconds_t)native_load_sleep_us);
    }
    if (during_load != NULL) {
        struct timespec until;
        void *ret = NULL;
        clock_gettime(CLOCK_REALTIME, &until);
        until.tv_sec += 2;
        if (pthread_create(&midload_worker, NULL, during_load, NULL) != 0) {
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        during_load_ok = pthread_timedjoin_np(midload_worker, &ret, &until) == 0 && ret == NULL;
    }
    for (size_t i = 0; i < sizeof(fake_modules) / sizeof(fake_modules[0]); i++) {
        if (!fake_modules[i].live) {
            uintptr_t h = next_mod_handle++;
            fake_modules[i].handle = h;
            fake_modules[i].size = next_module_size;
            fake_modules[i].live = 1;
            fake_nvml_used += next_module_size;
            *module = (CUmodule)h;
            if (post_load_hold_mem_op) {
                pthread_mutex_lock(&inflight_gate);
                post_load_mem_op_ready = 1;
                pthread_cond_broadcast(&inflight_cond);
                while (!post_load_mem_op_held) {
                    pthread_cond_wait(&inflight_cond, &inflight_gate);
                }
                pthread_mutex_unlock(&inflight_gate);
            }
            return CUDA_SUCCESS;
        }
    }
    return CUDA_ERROR_OUT_OF_MEMORY;
}

static CUresult stub_module_load(CUmodule *module, const char *fname) {
    (void)fname;
    return alloc_fake_module(module);
}

static CUresult stub_module_load_data(CUmodule *module, const void *image) {
    (void)image;
    return alloc_fake_module(module);
}

static CUresult stub_module_load_data_ex(CUmodule *module, const void *image,
                                         unsigned int numOptions,
                                         CUjit_option *options,
                                         void **optionValues) {
    (void)image;
    (void)numOptions;
    (void)options;
    (void)optionValues;
    return alloc_fake_module(module);
}

static CUresult stub_module_load_fat_binary(CUmodule *module,
                                            const void *fatCubin) {
    (void)fatCubin;
    return alloc_fake_module(module);
}

static int unload_signal_armed;

static CUresult stub_module_unload(CUmodule hmod) {
    unload_calls++;
    uintptr_t h = (uintptr_t)hmod;
    for (size_t i = 0; i < sizeof(fake_modules) / sizeof(fake_modules[0]); i++) {
        if (fake_modules[i].live && fake_modules[i].handle == h) {
            fake_nvml_used -= fake_modules[i].size;
            fake_modules[i].live = 0;
            /* The refund comes next and waits in lock_shrreg. */
            pthread_mutex_lock(&inflight_gate);
            if (unload_signal_armed) {
                unload_signal_armed = 0;
                shrreg_wait_entered = 1;
                pthread_cond_broadcast(&inflight_cond);
            }
            pthread_mutex_unlock(&inflight_gate);
            return CUDA_SUCCESS;
        }
    }
    return CUDA_ERROR_INVALID_HANDLE;
}

#if CUDA_VERSION >= 12000
static void fake_context_gone(CUcontext ctx);
static void fake_place_eager_libraries(CUcontext ctx);
#endif
/* Time a context create or destroy spends in the driver, as on a real GPU. */
static int ctx_op_delay_us;
/* cuCtxCreate leaves the current context alone, so threads creating contexts
 * do not change the one other threads load into. */
static int ctx_create_keeps_current;
static CUresult stub_ctx_create(CUcontext *pctx, unsigned int flags, CUdevice dev) {
    (void)flags;
    if (ctx_op_delay_us > 0) {
        usleep(ctx_op_delay_us);
    }
    if (dev != TEST_DEV) {
        return CUDA_ERROR_INVALID_DEVICE;
    }
    for (size_t i = 0; i < sizeof(fake_created_ctxs) / sizeof(fake_created_ctxs[0]); i++) {
        if (fake_created_ctxs[i] == NULL) {
            fake_created_ctxs[i] = (CUcontext)next_ctx_handle;
            next_ctx_handle += 0x100;
            *pctx = fake_created_ctxs[i];
            if (!ctx_create_keeps_current) {
                current_ctx = *pctx;
            }
#if CUDA_VERSION >= 12000
            fake_place_eager_libraries(*pctx);
#endif
            return CUDA_SUCCESS;
        }
    }
    return CUDA_ERROR_OUT_OF_MEMORY;
}

static CUresult stub_ctx_destroy(CUcontext ctx) {
    if (ctx == NULL) {
        return CUDA_ERROR_INVALID_CONTEXT;
    }
    if (ctx_op_delay_us > 0) {
        usleep(ctx_op_delay_us);
    }
    for (size_t i = 0; i < sizeof(fake_created_ctxs) / sizeof(fake_created_ctxs[0]); i++) {
        if (fake_created_ctxs[i] == ctx) {
            fake_created_ctxs[i] = NULL;
        }
    }
#if CUDA_VERSION >= 12000
    uint64_t held = fake_nvml_used;
    fake_context_gone(ctx);
    if (nvml_lag_ctx_free) {
        uint64_t freed = held - fake_nvml_used;
        fake_nvml_used += freed;
        nvml_lagged_free += freed;
    }
#endif
    for (int i = 0; i < FAKE_STACK_CTXS; i++) {
        if (fake_stack_ctx[i] == ctx) {
            fake_nvml_used = fake_nvml_used - fake_stack_val[i] * 1024;
            fake_stack_ctx[i] = NULL;
            fake_stack_val[i] = 0;
        }
    }
    if (current_ctx == ctx) {
        current_ctx = NULL;
    }
    return CUDA_SUCCESS;
}

static CUresult stub_primary_ctx_retain(CUcontext *pctx, CUdevice dev) {
    if (dev != TEST_DEV) {
        return CUDA_ERROR_INVALID_DEVICE;
    }
    primary_refcount++;
    *pctx = primary_ctx;
    current_ctx = primary_ctx;
#if CUDA_VERSION >= 12000
    if (primary_refcount == 1) {
        fake_place_eager_libraries(primary_ctx);
    }
#endif
    return CUDA_SUCCESS;
}

static CUresult stub_primary_ctx_release(CUdevice dev) {
    if (dev != TEST_DEV || primary_refcount <= 0) {
        return CUDA_ERROR_INVALID_CONTEXT;
    }
    primary_refcount--;
    if (primary_refcount == 0) {
        primary_ctx_gen++;
    }
    return CUDA_SUCCESS;
}

static CUresult stub_primary_ctx_get_state(CUdevice dev, unsigned int *flags,
                                           int *active) {
    if (dev != TEST_DEV) {
        return CUDA_ERROR_INVALID_DEVICE;
    }
    *flags = 0;
    *active = (primary_refcount > 0) ? 1 : 0;
    return CUDA_SUCCESS;
}

static int v2_resets, legacy_resets;

static CUresult stub_primary_ctx_reset(CUdevice dev) {
    if (dev != TEST_DEV) {
        return CUDA_ERROR_INVALID_DEVICE;
    }
    primary_ctx_gen++;
    v2_resets++;
    return CUDA_SUCCESS;
}

/* The driver's pre-11.0 cuDevicePrimaryCtxReset, which cudaDeviceReset looks
 * up through cuGetProcAddress. */
static CUresult stub_legacy_primary_ctx_reset(CUdevice dev) {
    if (dev != TEST_DEV) {
        return CUDA_ERROR_INVALID_DEVICE;
    }
    primary_ctx_gen++;
    legacy_resets++;
    return CUDA_SUCCESS;
}

/* A stream created in another context, for launches that must run there. */
#define OTHER_CTX_STREAM ((CUstream)(uintptr_t)0x6000)
static CUcontext other_stream_ctx;
static CUcontext pushed_ctx[8];
static int pushed_depth;

static CUcontext stream_ctx(CUstream stream) {
    return stream == OTHER_CTX_STREAM ? other_stream_ctx : current_ctx;
}

static CUresult stub_stream_get_ctx(CUstream stream, CUcontext *pctx) {
    if (stream == (CUstream)(uintptr_t)0x3) {
        maybe_wait_on_shrreg();
    }
    *pctx = stream_ctx(stream);
    return CUDA_SUCCESS;
}

static CUresult stub_ctx_push(CUcontext ctx) {
    if (ctx == NULL || pushed_depth == (int)(sizeof(pushed_ctx) / sizeof(pushed_ctx[0]))) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    pushed_ctx[pushed_depth++] = current_ctx;
    current_ctx = ctx;
    return CUDA_SUCCESS;
}

static CUresult stub_ctx_pop(CUcontext *pctx) {
    if (pushed_depth == 0) {
        return CUDA_ERROR_INVALID_CONTEXT;
    }
    if (pctx != NULL) {
        *pctx = current_ctx;
    }
    current_ctx = pushed_ctx[--pushed_depth];
    return CUDA_SUCCESS;
}

static CUresult stub_stream_synchronize(CUstream stream) {
    if (sync_releases_pool) {
        /* All of the pool's memory was freed, so it gives its backing back. */
        fake_nvml_used -= fake_pool_reserved_high;
        fake_pool_reserved_high = 0;
    }
    if (stream == (CUstream)(uintptr_t)0x1) {
        pthread_mutex_lock(&inflight_gate);
        stream_sync_entered = 1;
        pthread_cond_broadcast(&inflight_cond);
        while (stream_sync_hold) {
            pthread_cond_wait(&inflight_cond, &inflight_gate);
        }
        pthread_mutex_unlock(&inflight_gate);
    }
    return CUDA_SUCCESS;
}

static CUresult stub_stream_destroy(CUstream stream) {
    if (stream == (CUstream)(uintptr_t)0x6) {
        maybe_wait_on_shrreg();
    }
    return CUDA_SUCCESS;
}

static CUresult stub_ctx_synchronize(void) {
    return CUDA_SUCCESS;
}

static CUresult stub_graph_launch(CUgraphExec exec, CUstream stream) {
    (void)exec;
    if (stream == (CUstream)(uintptr_t)0x5) {
        maybe_wait_on_shrreg();
    }
    fake_nvml_used += graph_launch_nvml_bytes;
    return CUDA_SUCCESS;
}

static CUresult stub_mem_alloc_async(CUdeviceptr *dptr, size_t bytesize,
                                     CUstream stream) {
    (void)stream;
    *dptr = (CUdeviceptr)next_async_ptr;
    next_async_ptr += bytesize;
    if (!fake_capturing) {
        fake_nvml_used += bytesize;
        fake_pool_reserved_high += bytesize;
    }
    return CUDA_SUCCESS;
}

static CUresult stub_mem_free(CUdeviceptr dptr) {
    if (dptr == fake_graph_alloc_ptr && fake_graph_alloc_size > 0) {
        fake_nvml_used -= fake_graph_alloc_size;
        fake_graph_reserved = 0;
        fake_graph_alloc_size = 0;
    }
    return CUDA_SUCCESS;
}

static CUresult stub_mem_host_alloc(void **pp, size_t bytesize,
                                    unsigned int flags) {
    (void)bytesize;
    (void)flags;
    *pp = (void *)(uintptr_t)0x9000;
    return CUDA_SUCCESS;
}

static CUresult stub_mem_free_host(void *p) {
    (void)p;
    return CUDA_SUCCESS;
}

static CUresult stub_graph_add_mem_alloc_node(
    CUgraphNode *node, CUgraph graph, const CUgraphNode *deps, size_t num_deps,
    CUDA_MEM_ALLOC_NODE_PARAMS *params) {
    (void)graph;
    (void)deps;
    (void)num_deps;
    params->dptr = (CUdeviceptr)next_async_ptr;
    fake_graph_alloc_ptr = params->dptr;
    fake_graph_alloc_size = params->bytesize;
    next_async_ptr += params->bytesize;
    if (node != NULL) {
        *node = (CUgraphNode)(uintptr_t)0x1111;
    }
    return CUDA_SUCCESS;
}

static CUresult stub_graph_add_mem_free_node(
    CUgraphNode *node, CUgraph graph, const CUgraphNode *deps, size_t num_deps,
    CUdeviceptr dptr) {
    (void)graph;
    (void)deps;
    (void)num_deps;
    (void)dptr;
    if (node != NULL) {
        *node = (CUgraphNode)(uintptr_t)0x1112;
    }
    return CUDA_SUCCESS;
}

static CUresult stub_graph_add_node(CUgraphNode *node, CUgraph graph,
                                    const CUgraphNode *deps, size_t count,
                                    CUgraphNodeParams *params) {
    (void)graph;
    (void)deps;
    (void)count;
    (void)params;
    if (node != NULL) {
        *node = (CUgraphNode)(uintptr_t)0x1113;
    }
    return CUDA_SUCCESS;
}

static CUresult stub_graph_instantiate(CUgraphExec *exec, CUgraph graph,
                                       CUgraphNode *err, char *log,
                                       size_t buf_size) {
    (void)graph;
    (void)err;
    (void)log;
    (void)buf_size;
    *exec = (CUgraphExec)(uintptr_t)0x2222;
    return CUDA_SUCCESS;
}

static CUresult stub_graph_get_nodes(CUgraph graph, CUgraphNode *nodes,
                                     size_t *num_nodes) {
    (void)graph;
    (void)nodes;
    if (num_nodes != NULL) {
        *num_nodes = 0;
    }
    return CUDA_SUCCESS;
}

static CUresult stub_thread_exchange_capture_mode(CUstreamCaptureMode *mode) {
    (void)mode;
    return CUDA_SUCCESS;
}

static CUresult stub_device_get_graph_mem_attr(CUdevice dev,
                                               CUgraphMem_attribute attr,
                                               void *value) {
    (void)dev;
    if (attr == CU_GRAPH_MEM_ATTR_RESERVED_MEM_CURRENT) {
        *(cuuint64_t *)value = fake_graph_reserved;
        int pause_now = 0;
        pthread_mutex_lock(&inflight_gate);
        if (b3_pause_in_refresh) {
            b3_pause_in_refresh = 0;
            b3_in_refresh = 1;
            pause_now = 1;
            pthread_cond_broadcast(&inflight_cond);
        }
        pthread_mutex_unlock(&inflight_gate);
        if (pause_now) {
            usleep(40000);
        }
        return CUDA_SUCCESS;
    }
    return CUDA_ERROR_INVALID_VALUE;
}

static CUresult stub_device_graph_mem_trim(CUdevice dev) {
    (void)dev;
    if (fake_graph_reserved > 0) {
        fake_nvml_used -= fake_graph_reserved;
        fake_graph_reserved = 0;
    }
    int pause_now = 0;
    pthread_mutex_lock(&inflight_gate);
    if (b6_pause_in_trim) {
        b6_pause_in_trim = 0;
        b6_in_trim = 1;
        pause_now = 1;
        pthread_cond_broadcast(&inflight_cond);
    }
    pthread_mutex_unlock(&inflight_gate);
    if (pause_now) {
        usleep(40000);
    }
    return CUDA_SUCCESS;
}

/* With fake_capture_per_stream set, only the stream that began the capture
 * reports one, so launches on other streams run while it is open. */
static int fake_capture_per_stream;
static CUstream fake_capture_stream;

static CUresult stub_stream_begin_capture(CUstream stream,
                                          CUstreamCaptureMode mode) {
    (void)mode;
    fake_capture_stream = stream;
    fake_capturing = 1;
    fake_capture_id = 42;
    fake_capture_graph = (CUgraph)(uintptr_t)0x3333;
    return CUDA_SUCCESS;
}

static CUresult stub_stream_end_capture(CUstream stream, CUgraph *graph) {
    (void)stream;
    fake_capturing = 0;
    if (graph != NULL) {
        *graph = NULL;
    }
    return CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
}

static CUresult stub_event_create(CUevent *phEvent, unsigned int flags) {
    (void)flags;
    *phEvent = (CUevent)(uintptr_t)0x8888;
    return CUDA_SUCCESS;
}

static CUresult stub_event_record(CUevent hEvent, CUstream hStream) {
    (void)hEvent;
    (void)hStream;
    return CUDA_SUCCESS;
}

static CUresult stub_event_query(CUevent hEvent) {
    (void)hEvent;
    return CUDA_SUCCESS;
}

static CUresult stub_graph_destroy(CUgraph graph) {
    (void)graph;
    return CUDA_SUCCESS;
}

static CUresult stub_graph_exec_destroy(CUgraphExec exec) {
    (void)exec;
    return CUDA_SUCCESS;
}

static CUresult stub_device_get_count(int *count) {
    *count = 1;
    return CUDA_SUCCESS;
}

static CUresult stub_event_destroy(CUevent hEvent) {
    (void)hEvent;
    return CUDA_SUCCESS;
}

static CUresult stub_mem_free_async(CUdeviceptr dptr, CUstream stream) {
    (void)dptr;
    (void)stream;
    /* Backing stays cached in the CUDA stream pool until synchronize/trim. */
    return CUDA_SUCCESS;
}

static CUresult stub_device_get_mempool(CUmemoryPool *pool, CUdevice dev) {
    if (dev != TEST_DEV) {
        return CUDA_ERROR_INVALID_DEVICE;
    }
    *pool = (CUmemoryPool)(uintptr_t)0x777;
    return CUDA_SUCCESS;
}

static CUresult stub_mempool_get_attr(CUmemoryPool pool,
                                      CUmemPool_attribute attr, void *value) {
    (void)pool;
    if (attr == CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT) {
        if (fail_pool_snapshot_reads > 0) {
            fail_pool_snapshot_reads--;
            return CUDA_ERROR_UNKNOWN;
        }
        if (fail_pool_snapshot_until_load) {
            return CUDA_ERROR_UNKNOWN;
        }
    }
    if (attr == CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH ||
        attr == CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT) {
        *(size_t *)value = fake_pool_reserved_high;
        return CUDA_SUCCESS;
    }
    return CUDA_ERROR_INVALID_VALUE;
}

static CUresult stub_mempool_trim(CUmemoryPool pool, size_t keep) {
    (void)pool;
    (void)keep;
    return CUDA_SUCCESS;
}

static CUresult stub_stream_get_capture_info_v2(
    CUstream stream, CUstreamCaptureStatus *status_out, cuuint64_t *id_out,
    CUgraph *graph_out, const CUgraphNode **deps_out, size_t *num_deps_out) {
    if (fake_capturing && (!fake_capture_per_stream || stream == fake_capture_stream)) {
        if (status_out != NULL) *status_out = CU_STREAM_CAPTURE_STATUS_ACTIVE;
        if (id_out != NULL) *id_out = fake_capture_id;
        if (graph_out != NULL) *graph_out = fake_capture_graph;
    } else {
        if (status_out != NULL) *status_out = CU_STREAM_CAPTURE_STATUS_NONE;
        if (id_out != NULL) *id_out = 0;
        if (graph_out != NULL) *graph_out = NULL;
    }
    if (deps_out != NULL) *deps_out = NULL;
    if (num_deps_out != NULL) *num_deps_out = 0;
    return CUDA_SUCCESS;
}

#if CUDA_VERSION >= 12000
/* Fake CUlibrary driver for #442.  A load places lib_load_size at once; with
 * fake_loading_mode eager it places that much in every live context instead,
 * as the driver does.  The first use of a kernel in a context places
 * lib_first_use_size there.  Everything a library placed goes away with
 * cuLibraryUnload, and what it placed in a context goes away with that
 * context. */
typedef struct {
    uintptr_t handle;
    int live;
    size_t placed;
    int eager;
} fake_library_t;

typedef struct {
    uintptr_t kernel;
    CUcontext ctx;
    size_t size;
    int live;
} fake_kernel_place_t;

static fake_library_t fake_libraries[16];
static fake_kernel_place_t fake_kernel_places[192];
static uintptr_t next_lib_handle = 0x70000;
static size_t lib_load_size;
static size_t lib_first_use_size;
static int lib_unload_calls;
static _Atomic int launch_calls;
static int kernel_get_function_calls;
static CUresult next_launch_result = CUDA_SUCCESS;
static int first_use_sleep_us;
static CUmoduleLoadingMode fake_loading_mode = CU_MODULE_LAZY_LOADING;
/* Placed by the first global lookup of a library in a context. */
static size_t lib_global_size;
/* The memory sample right after the next launch fails. */
static int fail_sample_after_launch;
/* The memory sample right after the next library load fails. */
static int fail_sample_after_lib_load;
/* The next cuLibraryUnload fails and leaves the library loaded. */
static int fail_next_library_unload;
/* While set, a library load waits inside the driver call. */
static int lib_load_hold;
static int lib_load_inside;
/* The load waits after placing the library, as a real driver does. */
static int lib_load_wait_after_place;
static pthread_mutex_t lib_load_gate = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t lib_load_cond = PTHREAD_COND_INITIALIZER;


#define KERNEL_OF(lib) ((CUkernel)((lib) + 0x100))
#define FUNCTION_OF(kernel) ((CUfunction)((uintptr_t)(kernel) + 0x10))

static fake_library_t *fake_library(uintptr_t handle) {
    for (size_t i = 0; i < sizeof(fake_libraries) / sizeof(fake_libraries[0]); i++) {
        if (fake_libraries[i].live && fake_libraries[i].handle == handle) {
            return &fake_libraries[i];
        }
    }
    return NULL;
}

/* Records size placed in ctx for owner, a library or a kernel. */
static void fake_place(uintptr_t owner, CUcontext ctx, size_t size) {
    for (size_t i = 0; i < sizeof(fake_kernel_places) / sizeof(fake_kernel_places[0]); i++) {
        if (!fake_kernel_places[i].live) {
            fake_kernel_places[i] = (fake_kernel_place_t){owner, ctx, size, 1};
            fake_nvml_used += size;
            return;
        }
    }
}

static void lib_load_wait(void) {
    pthread_mutex_lock(&lib_load_gate);
    lib_load_inside = 1;
    pthread_cond_broadcast(&lib_load_cond);
    while (lib_load_hold) {
        pthread_cond_wait(&lib_load_cond, &lib_load_gate);
    }
    lib_load_inside = 0;
    pthread_mutex_unlock(&lib_load_gate);
}

static CUresult fake_library_load(CUlibrary *library) {
    /* Pre-load pool snapshots may be made to fail; the one after succeeds. */
    fail_pool_snapshot_until_load = 0;
    if (!lib_load_wait_after_place) {
        lib_load_wait();
    }
    if (fail_sample_after_lib_load) {
        fail_sample_after_lib_load = 0;
        fail_next_nvml_sample = 1;
    }
    for (size_t i = 0; i < sizeof(fake_libraries) / sizeof(fake_libraries[0]); i++) {
        if (!fake_libraries[i].live) {
            fake_libraries[i].handle = next_lib_handle;
            next_lib_handle += 0x1000;
            fake_libraries[i].live = 1;
            fake_libraries[i].eager = fake_loading_mode == CU_MODULE_EAGER_LOADING;
            if (fake_loading_mode == CU_MODULE_EAGER_LOADING) {
                fake_libraries[i].placed = 0;
                for (size_t c = 0; c < sizeof(fake_created_ctxs) / sizeof(fake_created_ctxs[0]);
                     c++) {
                    if (fake_created_ctxs[c] != NULL) {
                        fake_place(fake_libraries[i].handle, fake_created_ctxs[c], lib_load_size);
                    }
                }
                if (primary_refcount > 0) {
                    fake_place(fake_libraries[i].handle, primary_ctx, lib_load_size);
                }
            } else {
                fake_libraries[i].placed = lib_load_size;
                fake_nvml_used += lib_load_size;
            }
            *library = (CUlibrary)fake_libraries[i].handle;
            if (lib_load_wait_after_place) {
                lib_load_wait();
            }
            return CUDA_SUCCESS;
        }
    }
    return CUDA_ERROR_OUT_OF_MEMORY;
}

static CUresult stub_module_get_loading_mode(CUmoduleLoadingMode *mode) {
    *mode = fake_loading_mode;
    return CUDA_SUCCESS;
}

static CUresult stub_library_load_data(CUlibrary *library, const void *code,
                                       CUjit_option *jo, void **jv, unsigned int nj,
                                       CUlibraryOption *lo, void **lv, unsigned int nl) {
    (void)code; (void)jo; (void)jv; (void)nj; (void)lo; (void)lv; (void)nl;
    return fake_library_load(library);
}

static CUresult stub_library_load_from_file(CUlibrary *library, const char *file,
                                            CUjit_option *jo, void **jv, unsigned int nj,
                                            CUlibraryOption *lo, void **lv, unsigned int nl) {
    (void)file; (void)jo; (void)jv; (void)nj; (void)lo; (void)lv; (void)nl;
    return fake_library_load(library);
}

static CUresult stub_library_unload(CUlibrary library) {
    lib_unload_calls++;
    if (fail_next_library_unload) {
        fail_next_library_unload = 0;
        return CUDA_ERROR_UNKNOWN;
    }
    fake_library_t *lib = fake_library((uintptr_t)library);
    if (lib == NULL) {
        return CUDA_ERROR_INVALID_HANDLE;
    }
    fake_nvml_used -= lib->placed;
    lib->live = 0;
    for (size_t i = 0; i < sizeof(fake_kernel_places) / sizeof(fake_kernel_places[0]); i++) {
        if (fake_kernel_places[i].live &&
            (fake_kernel_places[i].kernel == (uintptr_t)KERNEL_OF((uintptr_t)library) ||
             fake_kernel_places[i].kernel == (uintptr_t)library)) {
            fake_nvml_used -= fake_kernel_places[i].size;
            fake_kernel_places[i].live = 0;
        }
    }
    return CUDA_SUCCESS;
}

/* The driver places every eager library in a context created after it. */
static void fake_place_eager_libraries(CUcontext ctx) {
    for (size_t i = 0; i < sizeof(fake_libraries) / sizeof(fake_libraries[0]); i++) {
        if (fake_libraries[i].live && fake_libraries[i].eager) {
            fake_place(fake_libraries[i].handle, ctx, lib_load_size);
        }
    }
}

static CUresult stub_library_get_global(CUdeviceptr *dptr, size_t *bytes, CUlibrary library,
                                        const char *name) {
    (void)name;
    if (fake_library((uintptr_t)library) == NULL || current_ctx == NULL) {
        return CUDA_ERROR_INVALID_HANDLE;
    }
    int placed = 0;
    for (size_t i = 0; i < sizeof(fake_kernel_places) / sizeof(fake_kernel_places[0]); i++) {
        placed |= fake_kernel_places[i].live &&
                  fake_kernel_places[i].kernel == (uintptr_t)library &&
                  fake_kernel_places[i].ctx == current_ctx;
    }
    if (!placed && lib_global_size > 0) {
        fake_place((uintptr_t)library, current_ctx, lib_global_size);
    }
    if (dptr != NULL) *dptr = (CUdeviceptr)0x5000;
    if (bytes != NULL) *bytes = 8;
    return CUDA_SUCCESS;
}

static CUresult stub_library_get_kernel(CUkernel *kernel, CUlibrary library, const char *name) {
    (void)name;
    if (fake_library((uintptr_t)library) == NULL) {
        return CUDA_ERROR_INVALID_HANDLE;
    }
    *kernel = KERNEL_OF((uintptr_t)library);
    return CUDA_SUCCESS;
}

#if CUDA_VERSION >= 12040
/* A fake library has one kernel. Like the driver, enumeration fills only
 * that entry and leaves the rest of a larger buffer as it was. */
static CUresult stub_library_enumerate_kernels(CUkernel *kernels, unsigned int n,
                                               CUlibrary library) {
    if (fake_library((uintptr_t)library) == NULL || n == 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    kernels[0] = KERNEL_OF((uintptr_t)library);
    return CUDA_SUCCESS;
}

static CUresult stub_library_get_kernel_count(unsigned int *count, CUlibrary library) {
    if (fake_library((uintptr_t)library) == NULL) {
        return CUDA_ERROR_INVALID_HANDLE;
    }
    *count = 1;
    return CUDA_SUCCESS;
}
#endif

/* The live library kernel behind handle, which may be the kernel itself or
 * the function cuKernelGetFunction returned for it; 0 for anything else. */
static uintptr_t fake_live_kernel(uintptr_t handle) {
    for (size_t i = 0; i < sizeof(fake_libraries) / sizeof(fake_libraries[0]); i++) {
        uintptr_t kernel = (uintptr_t)KERNEL_OF(fake_libraries[i].handle);
        if (fake_libraries[i].live &&
            (handle == kernel || handle == (uintptr_t)FUNCTION_OF(kernel))) {
            return kernel;
        }
    }
    return 0;
}

/* Lazy loading: the first use of a kernel in a context places it there. */
static void fake_first_use(uintptr_t handle, CUcontext ctx) {
    uintptr_t kernel = fake_live_kernel(handle);
    if (ctx == NULL || kernel == 0 || lib_first_use_size == 0) {
        return;
    }
    for (size_t i = 0; i < sizeof(fake_kernel_places) / sizeof(fake_kernel_places[0]); i++) {
        if (fake_kernel_places[i].live && fake_kernel_places[i].kernel == kernel &&
            fake_kernel_places[i].ctx == ctx) {
            return;
        }
    }
    for (size_t i = 0; i < sizeof(fake_kernel_places) / sizeof(fake_kernel_places[0]); i++) {
        if (!fake_kernel_places[i].live) {
            fake_kernel_places[i] = (fake_kernel_place_t){kernel, ctx, lib_first_use_size, 1};
            fake_nvml_used += lib_first_use_size;
            if (first_use_sleep_us > 0) {
                usleep((useconds_t)first_use_sleep_us);
            }
            return;
        }
    }
}

static void fake_context_gone(CUcontext ctx) {
    for (size_t i = 0; i < sizeof(fake_kernel_places) / sizeof(fake_kernel_places[0]); i++) {
        if (fake_kernel_places[i].live && fake_kernel_places[i].ctx == ctx) {
            fake_nvml_used -= fake_kernel_places[i].size;
            fake_kernel_places[i].live = 0;
        }
    }
}

static CUresult stub_kernel_get_function(CUfunction *func, CUkernel kernel) {
    kernel_get_function_calls++;
    fake_first_use((uintptr_t)kernel, current_ctx);
    *func = FUNCTION_OF(kernel);
    return CUDA_SUCCESS;
}

/* Local bytes per thread of fake kernels (0 for any other), and how often
 * HAMi asked. A launch grows its context's stack to the kernel's need, with
 * the memory behind it, as the driver does. */
#define FAKE_LOCAL_FNS 8
static CUfunction fake_local_fn[FAKE_LOCAL_FNS];
static int fake_local_bytes[FAKE_LOCAL_FNS];
static int fake_local_is_kernel[FAKE_LOCAL_FNS];
/* Concurrent launch tests reach the attribute stub from several threads. */
static _Atomic int func_attr_calls;
static int kernel_attr_calls;

static void set_fake_local_handle(CUfunction f, int bytes, int is_kernel) {
    for (int i = 0; i < FAKE_LOCAL_FNS; i++) {
        if (fake_local_fn[i] == f || fake_local_fn[i] == NULL) {
            fake_local_fn[i] = f;
            fake_local_bytes[i] = bytes;
            fake_local_is_kernel[i] = is_kernel;
            return;
        }
    }
}

static void set_fake_local(CUfunction f, int bytes) {
    set_fake_local_handle(f, bytes, 0);
}

static int fake_is_kernel(CUfunction f) {
    for (int i = 0; i < FAKE_LOCAL_FNS; i++) {
        if (fake_local_fn[i] == f) {
            return fake_local_is_kernel[i];
        }
    }
    return 0;
}

/* The kernel limits the fake driver reports and enforces (0: none set). */
static CUfunction fake_limit_fn;
static int fake_limit_max_threads;
static int fake_limit_max_dyn_shared = -1;

static int fake_func_attr(CUfunction f, CUfunction_attribute attrib);

static int fake_local_of(CUfunction f) {
    for (int i = 0; i < FAKE_LOCAL_FNS; i++) {
        if (fake_local_fn[i] == f) {
            return fake_local_bytes[i];
        }
    }
    return 0;
}

static int fake_func_attr(CUfunction f, CUfunction_attribute attrib) {
    if (attrib == CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES) {
        return fake_local_of(f);
    }
    if (f == fake_limit_fn && attrib == CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK) {
        return fake_limit_max_threads;
    }
    if (f == fake_limit_fn && attrib == CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES &&
        fake_limit_max_dyn_shared >= 0) {
        return fake_limit_max_dyn_shared;
    }
    return 0;
}

/* Like the driver, it rejects a CUkernel; cuKernelGetAttribute takes those.
 * The counters count local memory reads. */
static CUresult stub_func_get_attribute(int *pi, CUfunction_attribute attrib, CUfunction f) {
    if (attrib == CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES) {
        func_attr_calls++;
    }
    if (fake_is_kernel(f)) {
        return CUDA_ERROR_INVALID_HANDLE;
    }
    *pi = fake_func_attr(f, attrib);
    return CUDA_SUCCESS;
}

static CUresult stub_kernel_get_attribute(int *pi, CUfunction_attribute attrib, CUkernel k,
                                          CUdevice dev) {
    (void)dev;
    if (attrib == CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES) {
        kernel_attr_calls++;
    }
    *pi = fake_func_attr((CUfunction)k, attrib);
    return CUDA_SUCCESS;
}

/* One SM of 1024 threads: with the fake stack's 1 KiB per byte, the stack
 * growth estimate matches what the fake driver adds. */
static int fake_sm_count = 1;

static CUresult stub_device_get_attribute(int *pi, CUdevice_attribute attrib, CUdevice dev) {
    (void)dev;
    switch (attrib) {
    case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: *pi = fake_sm_count; break;
    case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR: *pi = 1024; break;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X: *pi = 1024; break;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y: *pi = 1024; break;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z: *pi = 64; break;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X: *pi = 2147483647; break;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y: *pi = 65535; break;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z: *pi = 65535; break;
    default: *pi = 0; break;
    }
    return CUDA_SUCCESS;
}

/* Blocks of a kernel one SM holds at once, for cooperative launches. */
static int fake_blocks_per_sm = 2;

static CUresult stub_occupancy(int *blocks, CUfunction f, int threads, size_t shared) {
    (void)f; (void)threads; (void)shared;
    *blocks = fake_blocks_per_sm;
    return CUDA_SUCCESS;
}

/* With fake_check_limits set, the fake driver refuses a launch past the
 * device or kernel limits before it touches the stack, as the driver does. */
static int fake_check_limits;

static CUresult fake_launch_check(CUfunction f, unsigned int gx, unsigned int gy, unsigned int gz,
                                  unsigned int bx, unsigned int by, unsigned int bz,
                                  unsigned int shared, int cooperative) {
    if (!fake_check_limits) {
        return CUDA_SUCCESS;
    }
    uint64_t threads = (uint64_t)bx * by * bz;
    int max_threads = fake_func_attr(f, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK);
    if (bx > 1024 || by > 1024 || bz > 64 || gy > 65535 || gz > 65535 || threads > 1024 ||
        (max_threads > 0 && threads > (uint64_t)max_threads) ||
        (f == fake_limit_fn && fake_limit_max_dyn_shared >= 0 &&
         shared > (unsigned int)fake_limit_max_dyn_shared)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (cooperative && (uint64_t)gx * gy * gz > (uint64_t)fake_blocks_per_sm * fake_sm_count) {
        return CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE;
    }
    return CUDA_SUCCESS;
}

/* A stack limit another thread sets while a launch is being dispatched. */
static size_t fake_set_stack_during_launch;

/* Process memory samples fail from the dispatch on, so nothing after the
 * launch can be measured. */
static int fake_fail_samples_from_dispatch;

/* The driver rejects an empty grid or block before it touches the stack. */
static int fake_empty_launch(unsigned int gx, unsigned int gy, unsigned int gz,
                             unsigned int bx, unsigned int by, unsigned int bz) {
    return gx == 0 || gy == 0 || gz == 0 || bx == 0 || by == 0 || bz == 0;
}

static void fake_launch_grows_stack(CUfunction f, CUcontext ctx) {
    size_t need = (size_t)fake_local_of(f);
    size_t *stack = fake_stack_slot(ctx);
    if (need > *stack) {
        fake_nvml_used += (need - *stack) * 1024;
        *stack = need;
    }
}

/* The device malloc heap, which the fake driver (like the real one) backs
 * only when a kernel that calls malloc is first launched: setting it changes
 * no memory. Once used it cannot be changed. */
static size_t fake_heap_limit = 8 * MIB;
static int fake_heap_used;
/* The next launch calls malloc, so the driver backs the heap. */
static int fake_launch_backs_heap;
/* The next read of the heap limit after it is set fails. */
static int fake_heap_get_fails_after_set;
static int fake_heap_get_fails;
/* The driver rounds the heap limit up to a multiple of this, when set. */
static size_t fake_heap_round;
/* The first read of the heap limit after the next launch fails. */
static int fake_heap_get_fails_after_launch;
/* Another launch, outside the load lock, backs the heap right after the
 * sample that follows the next launch. */
static int other_backs_heap_after_launch;

static void other_launch_backs_heap(void) {
    fake_nvml_used += fake_heap_limit;
    fake_heap_used = 1;
}

static CUresult stub_launch_kernel(CUfunction f, unsigned int gx, unsigned int gy,
                                   unsigned int gz, unsigned int bx, unsigned int by,
                                   unsigned int bz, unsigned int shared, CUstream stream,
                                   void **params, void **extra) {
    (void)params; (void)extra;
    launch_calls++;
    if (fake_empty_launch(gx, gy, gz, bx, by, bz)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    CUresult limits = fake_launch_check(f, gx, gy, gz, bx, by, bz, shared, 0);
    if (limits != CUDA_SUCCESS) {
        return limits;
    }
    if (fake_fail_samples_from_dispatch) {
        fake_fail_samples_from_dispatch = 0;
        nvml_fail_sample = nvml_samples + 1;
        nvml_fail_count = 16;
    }
    if (fake_set_stack_during_launch != 0) {
        size_t value = fake_set_stack_during_launch;
        fake_set_stack_during_launch = 0;
        if (cuCtxSetLimit(CU_LIMIT_STACK_SIZE, value) != CUDA_SUCCESS) {
            return CUDA_ERROR_UNKNOWN;
        }
    }
    if (next_launch_result != CUDA_SUCCESS) {
        return next_launch_result;
    }
    fake_first_use((uintptr_t)f, stream_ctx(stream));
    fake_launch_grows_stack(f, stream_ctx(stream));
    if (fake_launch_backs_heap && !fake_heap_used) {
        fake_launch_backs_heap = 0;
        fake_nvml_used += fake_heap_limit;
        fake_heap_used = 1;
    }
    if (fake_heap_get_fails_after_launch) {
        fake_heap_get_fails_after_launch = 0;
        fake_heap_get_fails = 1;
    }
    if (other_backs_heap_after_launch) {
        other_backs_heap_after_launch = 0;
        after_next_sample = other_launch_backs_heap;
    }
    if (fail_sample_after_launch) {
        fail_sample_after_launch = 0;
        fail_next_nvml_sample = 1;
    }
    return CUDA_SUCCESS;
}

static CUresult stub_launch_kernel_ex(const CUlaunchConfig *config, CUfunction f,
                                      void **params, void **extra) {
    (void)params; (void)extra;
    launch_calls++;
    if (fake_empty_launch(config->gridDimX, config->gridDimY, config->gridDimZ,
                          config->blockDimX, config->blockDimY, config->blockDimZ)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    int cooperative = 0;
    for (unsigned int i = 0; config->attrs != NULL && i < config->numAttrs; i++) {
        cooperative |= config->attrs[i].id == CU_LAUNCH_ATTRIBUTE_COOPERATIVE &&
                       config->attrs[i].value.cooperative;
    }
    CUresult limits = fake_launch_check(f, config->gridDimX, config->gridDimY, config->gridDimZ,
                                        config->blockDimX, config->blockDimY, config->blockDimZ,
                                        config->sharedMemBytes, cooperative);
    if (limits != CUDA_SUCCESS) {
        return limits;
    }
    if (next_launch_result != CUDA_SUCCESS) {
        return next_launch_result;
    }
    fake_first_use((uintptr_t)f, stream_ctx(config->hStream));
    fake_launch_grows_stack(f, stream_ctx(config->hStream));
    return CUDA_SUCCESS;
}

static CUresult stub_launch_cooperative(CUfunction f, unsigned int gx, unsigned int gy,
                                        unsigned int gz, unsigned int bx, unsigned int by,
                                        unsigned int bz, unsigned int shared, CUstream stream,
                                        void **params) {
    (void)params;
    launch_calls++;
    if (fake_empty_launch(gx, gy, gz, bx, by, bz)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    CUresult limits = fake_launch_check(f, gx, gy, gz, bx, by, bz, shared, 1);
    if (limits != CUDA_SUCCESS) {
        return limits;
    }
    if (next_launch_result != CUDA_SUCCESS) {
        return next_launch_result;
    }
    fake_first_use((uintptr_t)f, stream_ctx(stream));
    fake_launch_grows_stack(f, stream_ctx(stream));
    return CUDA_SUCCESS;
}
#endif

static uint64_t current_module_size(void) {
    shrreg_proc_slot_t *slot = find_proc_by_hostpid(getpid());
    if (slot == NULL) {
        return UINT64_MAX;
    }
    return atomic_load_explicit(&slot->used[TEST_DEV].module_size,
                                memory_order_acquire);
}

/* A stack limit the fake driver refuses to set (0: none), to fail a restore. */
static size_t fake_refused_stack_limit;

/* Bytes another context's teardown frees while a limit is being set (0:
 * none), as if cuCtxDestroy ran on another thread between the samples. */
static size_t fake_teardown_frees;

/* Release one primary context reference between the samples, as another
 * thread dropping one of two references would. */
static int fake_release_primary_during_set;

static int ctx_set_limit_calls;

static CUresult stub_ctx_set_limit(CUlimit limit, size_t value) {
    ctx_set_limit_calls++;
    if (current_ctx == NULL) {
        return CUDA_ERROR_INVALID_CONTEXT;
    }
    if (fake_teardown_frees > 0) {
        module_teardown_begin();
        fake_nvml_used -= fake_teardown_frees;
        module_teardown_end();
    }
    if (fake_release_primary_during_set) {
        fake_release_primary_during_set = 0;
        if (cuDevicePrimaryCtxRelease_v2(TEST_DEV) != CUDA_SUCCESS) {
            return CUDA_ERROR_UNKNOWN;
        }
    }
    if (limit == CU_LIMIT_PERSISTING_L2_CACHE_SIZE) {
        return CUDA_ERROR_UNSUPPORTED_LIMIT;
    }
    if (limit == CU_LIMIT_STACK_SIZE && value == fake_refused_stack_limit) {
        return CUDA_ERROR_UNKNOWN;
    }
    if (limit == CU_LIMIT_STACK_SIZE) {
        fake_nvml_used = fake_nvml_used - fake_stack_limit * 1024 + value * 1024;
        fake_stack_limit = value;
    }
    if (limit == CU_LIMIT_MALLOC_HEAP_SIZE) {
        if (fake_heap_used) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        fake_heap_limit = fake_heap_round != 0
                              ? (value + fake_heap_round - 1) / fake_heap_round * fake_heap_round
                              : value;
        fake_heap_get_fails = fake_heap_get_fails_after_set;
        fake_heap_get_fails_after_set = 0;
    }
    return CUDA_SUCCESS;
}

/* Samples taken when the old limit was last read. The baseline sample is
 * taken under the module-load lock, so a read after it is under the lock. */
static int nvml_samples_at_get_limit;

static CUresult stub_ctx_get_limit(size_t *value, CUlimit limit) {
    if (current_ctx == NULL) {
        return CUDA_ERROR_INVALID_CONTEXT;
    }
    nvml_samples_at_get_limit = nvml_samples;
    if (limit == CU_LIMIT_PERSISTING_L2_CACHE_SIZE) {
        return CUDA_ERROR_UNSUPPORTED_LIMIT;
    }
    if (limit == CU_LIMIT_MALLOC_HEAP_SIZE && fake_heap_get_fails) {
        fake_heap_get_fails = 0;
        return CUDA_ERROR_UNKNOWN;
    }
    *value = limit == CU_LIMIT_STACK_SIZE ? fake_stack_limit
           : limit == CU_LIMIT_MALLOC_HEAP_SIZE ? fake_heap_limit : 0;
    return CUDA_SUCCESS;
}

static uint64_t current_context_size(void) {
    shrreg_proc_slot_t *slot = find_proc_by_hostpid(getpid());
    if (slot == NULL) {
        return UINT64_MAX;
    }
    return atomic_load_explicit(&slot->used[TEST_DEV].context_size,
                                memory_order_acquire);
}

static void init_stub_table(void) {
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxSetLimit)].fn_ptr =
        (void *)stub_ctx_set_limit;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxGetLimit)].fn_ptr =
        (void *)stub_ctx_get_limit;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxGetCurrent)].fn_ptr =
        (void *)stub_ctx_get_current;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxGetDevice)].fn_ptr =
        (void *)stub_ctx_get_device;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxGetId)].fn_ptr =
        (void *)stub_ctx_get_id;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuModuleLoad)].fn_ptr =
        (void *)stub_module_load;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuModuleLoadData)].fn_ptr =
        (void *)stub_module_load_data;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuModuleLoadDataEx)].fn_ptr =
        (void *)stub_module_load_data_ex;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuModuleLoadFatBinary)].fn_ptr =
        (void *)stub_module_load_fat_binary;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuModuleUnload)].fn_ptr =
        (void *)stub_module_unload;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxDestroy_v2)].fn_ptr =
        (void *)stub_ctx_destroy;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxCreate_v2)].fn_ptr =
        (void *)stub_ctx_create;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuDevicePrimaryCtxRetain)].fn_ptr =
        (void *)stub_primary_ctx_retain;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuDevicePrimaryCtxRelease_v2)].fn_ptr =
        (void *)stub_primary_ctx_release;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuDevicePrimaryCtxGetState)].fn_ptr =
        (void *)stub_primary_ctx_get_state;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuDevicePrimaryCtxReset_v2)].fn_ptr =
        (void *)stub_primary_ctx_reset;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuStreamGetCtx)].fn_ptr =
        (void *)stub_stream_get_ctx;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxPushCurrent_v2)].fn_ptr = (void *)stub_ctx_push;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxPopCurrent_v2)].fn_ptr = (void *)stub_ctx_pop;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuStreamSynchronize)].fn_ptr =
        (void *)stub_stream_synchronize;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxSynchronize)].fn_ptr =
        (void *)stub_ctx_synchronize;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuGraphLaunch)].fn_ptr =
        (void *)stub_graph_launch;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuStreamDestroy_v2)].fn_ptr =
        (void *)stub_stream_destroy;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuMemAllocAsync)].fn_ptr =
        (void *)stub_mem_alloc_async;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuMemFreeAsync)].fn_ptr =
        (void *)stub_mem_free_async;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuDeviceGetMemPool)].fn_ptr =
        (void *)stub_device_get_mempool;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuMemPoolGetAttribute)].fn_ptr =
        (void *)stub_mempool_get_attr;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuMemPoolTrimTo)].fn_ptr =
        (void *)stub_mempool_trim;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuStreamGetCaptureInfo_v2)].fn_ptr =
        (void *)stub_stream_get_capture_info_v2;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuMemFree_v2)].fn_ptr =
        (void *)stub_mem_free;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuMemHostAlloc)].fn_ptr =
        (void *)stub_mem_host_alloc;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuMemFreeHost)].fn_ptr =
        (void *)stub_mem_free_host;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuGraphAddMemAllocNode)].fn_ptr =
        (void *)stub_graph_add_mem_alloc_node;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuGraphAddMemFreeNode)].fn_ptr =
        (void *)stub_graph_add_mem_free_node;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuGraphAddNode)].fn_ptr =
        (void *)stub_graph_add_node;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuGraphInstantiate)].fn_ptr =
        (void *)stub_graph_instantiate;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuGraphGetNodes)].fn_ptr =
        (void *)stub_graph_get_nodes;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuThreadExchangeStreamCaptureMode)].fn_ptr =
        (void *)stub_thread_exchange_capture_mode;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuDeviceGetGraphMemAttribute)].fn_ptr =
        (void *)stub_device_get_graph_mem_attr;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuDeviceGraphMemTrim)].fn_ptr =
        (void *)stub_device_graph_mem_trim;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuStreamBeginCapture_v2)].fn_ptr =
        (void *)stub_stream_begin_capture;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuStreamEndCapture)].fn_ptr =
        (void *)stub_stream_end_capture;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuEventCreate)].fn_ptr =
        (void *)stub_event_create;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuEventRecord)].fn_ptr =
        (void *)stub_event_record;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuEventQuery)].fn_ptr =
        (void *)stub_event_query;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuEventDestroy_v2)].fn_ptr =
        (void *)stub_event_destroy;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuDeviceGetCount)].fn_ptr =
        (void *)stub_device_get_count;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuGraphDestroy)].fn_ptr =
        (void *)stub_graph_destroy;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuGraphExecDestroy)].fn_ptr =
        (void *)stub_graph_exec_destroy;
#if CUDA_VERSION >= 12000
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuLibraryLoadData)].fn_ptr =
        (void *)stub_library_load_data;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuModuleGetLoadingMode)].fn_ptr =
        (void *)stub_module_get_loading_mode;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuLibraryLoadFromFile)].fn_ptr =
        (void *)stub_library_load_from_file;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuLibraryUnload)].fn_ptr =
        (void *)stub_library_unload;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuLibraryGetKernel)].fn_ptr =
        (void *)stub_library_get_kernel;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuKernelGetFunction)].fn_ptr =
        (void *)stub_kernel_get_function;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuLaunchKernel)].fn_ptr =
        (void *)stub_launch_kernel;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuFuncGetAttribute)].fn_ptr =
        (void *)stub_func_get_attribute;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuKernelGetAttribute)].fn_ptr =
        (void *)stub_kernel_get_attribute;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuLaunchKernelEx)].fn_ptr =
        (void *)stub_launch_kernel_ex;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuLaunchCooperativeKernel)].fn_ptr =
        (void *)stub_launch_cooperative;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuLibraryGetGlobal)].fn_ptr =
        (void *)stub_library_get_global;
#if CUDA_VERSION >= 12040
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuLibraryEnumerateKernels)].fn_ptr =
        (void *)stub_library_enumerate_kernels;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuLibraryGetKernelCount)].fn_ptr =
        (void *)stub_library_get_kernel_count;
#endif
#endif
}

static int run_canceled_sync(void *(*sync_worker)(void *)) {
    pthread_t worker, probe;
    void *worker_ret = NULL;
    struct timespec deadline;

    pthread_mutex_lock(&inflight_gate);
    shrreg_wait_armed = 1;
    shrreg_wait_entered = 0;
    canceled_sync_done = 0;
    gates_usable = 0;
    pthread_mutex_unlock(&inflight_gate);

    lock_shrreg();
    REQUIRE(pthread_create(&worker, NULL, sync_worker, NULL) == 0);
    pthread_mutex_lock(&inflight_gate);
    while (!shrreg_wait_entered) {
        pthread_cond_wait(&inflight_cond, &inflight_gate);
    }
    pthread_mutex_unlock(&inflight_gate);
    usleep(10000);
    REQUIRE(pthread_cancel(worker) == 0);
    usleep(10000);
    unlock_shrreg();
    REQUIRE(pthread_join(worker, &worker_ret) == 0);
    REQUIRE(worker_ret == PTHREAD_CANCELED);
    int done = canceled_sync_done;

    /* A cancelled bookkeeping step would leave graph_mutex held or the gate
     * count raised; probe from another thread so that shows up as a failure
     * instead of a hang. */
    REQUIRE(pthread_create(&probe, NULL, gate_probe_worker, NULL) == 0);
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_sec += 2;
    pthread_mutex_lock(&inflight_gate);
    while (!gates_usable) {
        if (pthread_cond_timedwait(&inflight_cond, &inflight_gate, &deadline) != 0) {
            break;
        }
    }
    int usable = gates_usable;
    pthread_mutex_unlock(&inflight_gate);
    REQUIRE(usable);
    REQUIRE(pthread_join(probe, NULL) == 0);
    REQUIRE(done);
    return 0;
}

/* A stuck gate from one case would hang the next, so each runs in a child. */
static int run_canceled_sync_isolated(void *(*sync_worker)(void *)) {
    int status = 0;
    fflush(NULL);
    pid_t pid = fork();
    if (pid == 0) {
        alarm(5);
        /* Attach the shared region now.  Done lazily, the worker would take
         * lock_shrreg while this thread holds it. */
        ensure_initialized();
        _exit(run_canceled_sync(sync_worker));
    }
    REQUIRE(pid > 0 && waitpid(pid, &status, 0) == pid);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}

static CUmodule unload_target;

static void *canceled_unload_worker(void *arg) {
    (void)arg;
    (void)cuModuleUnload(unload_target);
    pthread_testcancel();
    return NULL;
}

/* A cancel while cuModuleUnload waits to refund must not lose the refund. */
static int run_canceled_unload(void) {
    pthread_t worker;
    void *worker_ret = NULL;

    next_module_size = 64 * MIB;
    REQUIRE(cuModuleLoadData(&unload_target, "ptx") == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 64 * MIB);
    pthread_mutex_lock(&inflight_gate);
    unload_signal_armed = 1;
    shrreg_wait_entered = 0;
    pthread_mutex_unlock(&inflight_gate);

    lock_shrreg();
    REQUIRE(pthread_create(&worker, NULL, canceled_unload_worker, NULL) == 0);
    pthread_mutex_lock(&inflight_gate);
    while (!shrreg_wait_entered) {
        pthread_cond_wait(&inflight_cond, &inflight_gate);
    }
    pthread_mutex_unlock(&inflight_gate);
    usleep(50000);
    REQUIRE(pthread_cancel(worker) == 0);
    usleep(10000);
    unlock_shrreg();
    REQUIRE(pthread_join(worker, &worker_ret) == 0);
    REQUIRE(worker_ret == PTHREAD_CANCELED);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);
    return 0;
}

static int run_canceled_unload_isolated(void) {
    int status = 0;
    fflush(NULL);
    pid_t pid = fork();
    if (pid == 0) {
        alarm(5);
        ensure_initialized();
        _exit(run_canceled_unload());
    }
    REQUIRE(pid > 0 && waitpid(pid, &status, 0) == pid);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}

static int cancel_state_now(int set_to) {
    int old;
    pthread_setcancelstate(set_to, &old);
    return old;
}

/* The gate restores the caller's cancel state only at the outermost leave. */
static int run_gate_cancel_state(void) {
    int saved = cancel_state_now(PTHREAD_CANCEL_DISABLE);
    memory_op_enter();
    memory_op_leave();
    REQUIRE(cancel_state_now(PTHREAD_CANCEL_ENABLE) == PTHREAD_CANCEL_DISABLE);
    memory_op_enter();
    memory_op_enter();
    memory_op_leave();
    REQUIRE(cancel_state_now(PTHREAD_CANCEL_DISABLE) == PTHREAD_CANCEL_DISABLE);
    memory_op_leave();
    REQUIRE(cancel_state_now(PTHREAD_CANCEL_ENABLE) == PTHREAD_CANCEL_ENABLE);
    cancel_state_now(saved);
    return 0;
}

static int run_isolated_case(int (*fn)(void), const char *name) {
    int status = 0;
    fflush(NULL);
    pid_t pid = fork();
    if (pid == 0) {
        alarm(4);
        ensure_initialized();
        ensure_hostpid();
        int rc = fn();
        fflush(NULL);
        _exit(rc);
    }
    if (pid < 0 || waitpid(pid, &status, 0) != pid) {
        fprintf(stderr, "FAIL %s: waitpid failed\n", name);
        return 1;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "FAIL %s (status=%d sig=%d)\n", name,
                WIFEXITED(status) ? WEXITSTATUS(status) : -1,
                WIFSIGNALED(status) ? WTERMSIG(status) : 0);
        return 1;
    }
    return 0;
}

static void *hold_mem_op_helper(void *arg) {
    (void)arg;
    memory_op_enter();
    pthread_mutex_lock(&inflight_gate);
    post_load_mem_op_held = 1;
    pthread_cond_broadcast(&inflight_cond);
    while (!post_load_mem_op_release) {
        pthread_cond_wait(&inflight_cond, &inflight_gate);
    }
    pthread_mutex_unlock(&inflight_gate);
    memory_op_leave();
    return NULL;
}

static CUmodule post_cancel_mod;
static CUresult post_cancel_res;

static void *canceled_module_load_worker(void *arg) {
    (void)arg;
    post_cancel_res = cuModuleLoadData(&post_cancel_mod, "ptx_post_cancel");
    pthread_testcancel();
    return NULL;
}

/* 11a (B1): Cancel during post-load memory_sampling_enter must not leave a
 * resident module uncharged. */
static int test_b1_post_load_sampling_cancel(void) {
    pthread_t loader, helper;
    void *loader_ret = NULL;

    post_cancel_mod = NULL;
    post_cancel_res = CUDA_ERROR_UNKNOWN;
    next_module_size = 64 * MIB;
    pthread_mutex_lock(&inflight_gate);
    post_load_hold_mem_op = 1;
    post_load_mem_op_ready = 0;
    post_load_mem_op_held = 0;
    post_load_mem_op_release = 0;
    pthread_mutex_unlock(&inflight_gate);

    REQUIRE(pthread_create(&loader, NULL, canceled_module_load_worker,
                           NULL) == 0);
    pthread_mutex_lock(&inflight_gate);
    while (!post_load_mem_op_ready) {
        pthread_cond_wait(&inflight_cond, &inflight_gate);
    }
    pthread_mutex_unlock(&inflight_gate);

    REQUIRE(pthread_create(&helper, NULL, hold_mem_op_helper, NULL) == 0);
    pthread_mutex_lock(&inflight_gate);
    while (!post_load_mem_op_held) {
        pthread_cond_wait(&inflight_cond, &inflight_gate);
    }
    pthread_mutex_unlock(&inflight_gate);

    /* Wait until loader reaches post-load memory_sampling_enter(). */
    usleep(25000);
    REQUIRE(pthread_cancel(loader) == 0);
    usleep(20000);

    pthread_mutex_lock(&inflight_gate);
    post_load_mem_op_release = 1;
    pthread_cond_broadcast(&inflight_cond);
    pthread_mutex_unlock(&inflight_gate);

    REQUIRE(pthread_join(helper, NULL) == 0);
    REQUIRE(pthread_join(loader, &loader_ret) == 0);
    REQUIRE(loader_ret == PTHREAD_CANCELED);
    REQUIRE(fake_nvml_used == 64 * MIB);
    REQUIRE(current_module_size() == 64 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 64 * MIB);
    REQUIRE(cuModuleUnload(post_cancel_mod) == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 0);
    return 0;
}

/* 11b (B1): Cancel during post-load module_admit_loaded (lock_shrreg) must
 * still charge the resident module. */
static int test_b1_post_load_admission_cancel(void) {
    pthread_t loader;
    void *loader_ret = NULL;

    post_cancel_mod = NULL;
    next_module_size = 64 * MIB;
    pthread_mutex_lock(&inflight_gate);
    post_load_admit_wait = 1;
    post_load_nvml_calls = 0;
    post_load_admit_armed = 0;
    post_load_admit_locked = 0;
    pthread_mutex_unlock(&inflight_gate);

    REQUIRE(pthread_create(&loader, NULL, canceled_module_load_worker,
                           NULL) == 0);
    pthread_mutex_lock(&inflight_gate);
    while (!post_load_admit_armed) {
        pthread_cond_wait(&inflight_cond, &inflight_gate);
    }
    pthread_mutex_unlock(&inflight_gate);

    /* Hold shrreg before post-load sample exits, so reserve_module_memory waits. */
    lock_shrreg();
    pthread_mutex_lock(&inflight_gate);
    post_load_admit_locked = 1;
    pthread_cond_broadcast(&inflight_cond);
    pthread_mutex_unlock(&inflight_gate);

    usleep(25000);
    REQUIRE(pthread_cancel(loader) == 0);
    usleep(20000);
    unlock_shrreg();

    REQUIRE(pthread_join(loader, &loader_ret) == 0);
    REQUIRE(loader_ret == PTHREAD_CANCELED);
    REQUIRE(fake_nvml_used == 64 * MIB);
    REQUIRE(current_module_size() == 64 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 64 * MIB);
    REQUIRE(cuModuleUnload(post_cancel_mod) == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 0);
    return 0;
}

/* 11c (B1): Pre-load cancellation in begin_module_load must remain responsive. */
static int test_b1_pre_load_cancel_responsive(void) {
    pthread_t loader;
    void *loader_ret = NULL;
    CUmodule after_mod = NULL;

    module_graph_enter();
    next_module_size = 64 * MIB;
    REQUIRE(pthread_create(&loader, NULL, canceled_module_load_worker,
                           NULL) == 0);
    usleep(20000);
    REQUIRE(pthread_cancel(loader) == 0);
    /* Must cancel immediately while module_graph_enter is still held. */
    REQUIRE(pthread_join(loader, &loader_ret) == 0);
    REQUIRE(loader_ret == PTHREAD_CANCELED);
    module_graph_leave();

    REQUIRE(fake_nvml_used == 0);
    REQUIRE(current_module_size() == 0);
    REQUIRE(cuModuleLoadData(&after_mod, "after_preload_cancel") == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 64 * MIB);
    REQUIRE(cuModuleUnload(after_mod) == CUDA_SUCCESS);
    return 0;
}

static int nested_in_outer;
static int nested_proceed;
static int nested_sampler_started;

static void *nested_mem_op_worker(void *arg) {
    (void)arg;
    memory_op_enter();
    pthread_mutex_lock(&inflight_gate);
    nested_in_outer = 1;
    pthread_cond_broadcast(&inflight_cond);
    while (!nested_proceed) {
        pthread_cond_wait(&inflight_cond, &inflight_gate);
    }
    pthread_mutex_unlock(&inflight_gate);
    memory_op_enter();
    memory_op_leave();
    memory_op_leave();
    return NULL;
}

static void *waiting_sampler_worker(void *arg) {
    (void)arg;
    pthread_mutex_lock(&inflight_gate);
    nested_sampler_started = 1;
    pthread_cond_broadcast(&inflight_cond);
    pthread_mutex_unlock(&inflight_gate);
    memory_sampling_enter();
    memory_sampling_leave();
    return NULL;
}

/* 12a (B2): Nested memory_op_enter while a sampler waits must not deadlock. */
static int test_b2_nested_mem_op_no_deadlock(void) {
    pthread_t worker, sampler;
    nested_in_outer = 0;
    nested_proceed = 0;
    nested_sampler_started = 0;

    REQUIRE(pthread_create(&worker, NULL, nested_mem_op_worker, NULL) == 0);
    pthread_mutex_lock(&inflight_gate);
    while (!nested_in_outer) {
        pthread_cond_wait(&inflight_cond, &inflight_gate);
    }
    pthread_mutex_unlock(&inflight_gate);

    REQUIRE(pthread_create(&sampler, NULL, waiting_sampler_worker, NULL) == 0);
    pthread_mutex_lock(&inflight_gate);
    while (!nested_sampler_started) {
        pthread_cond_wait(&inflight_cond, &inflight_gate);
    }
    pthread_mutex_unlock(&inflight_gate);
    usleep(20000);

    pthread_mutex_lock(&inflight_gate);
    nested_proceed = 1;
    pthread_cond_broadcast(&inflight_cond);
    pthread_mutex_unlock(&inflight_gate);

    REQUIRE(pthread_join(worker, NULL) == 0);
    REQUIRE(pthread_join(sampler, NULL) == 0);
    return 0;
}

static void *nested_mod_graph_worker(void *arg) {
    (void)arg;
    module_graph_enter();
    pthread_mutex_lock(&inflight_gate);
    nested_in_outer = 1;
    pthread_cond_broadcast(&inflight_cond);
    while (!nested_proceed) {
        pthread_cond_wait(&inflight_cond, &inflight_gate);
    }
    pthread_mutex_unlock(&inflight_gate);
    module_graph_enter();
    module_graph_leave();
    module_graph_leave();
    return NULL;
}

static void *waiting_quiescer_worker(void *arg) {
    (void)arg;
    pthread_mutex_lock(&inflight_gate);
    nested_sampler_started = 1;
    pthread_cond_broadcast(&inflight_cond);
    pthread_mutex_unlock(&inflight_gate);
    module_graph_quiesce_enter();
    module_graph_quiesce_leave();
    return NULL;
}

/* 12b (B2): Nested module_graph_enter while a quiescer waits must not deadlock. */
static int test_b2_nested_mod_graph_no_deadlock(void) {
    pthread_t worker, quiescer;
    nested_in_outer = 0;
    nested_proceed = 0;
    nested_sampler_started = 0;

    REQUIRE(pthread_create(&worker, NULL, nested_mod_graph_worker, NULL) == 0);
    pthread_mutex_lock(&inflight_gate);
    while (!nested_in_outer) {
        pthread_cond_wait(&inflight_cond, &inflight_gate);
    }
    pthread_mutex_unlock(&inflight_gate);

    REQUIRE(pthread_create(&quiescer, NULL, waiting_quiescer_worker, NULL) == 0);
    pthread_mutex_lock(&inflight_gate);
    while (!nested_sampler_started) {
        pthread_cond_wait(&inflight_cond, &inflight_gate);
    }
    pthread_mutex_unlock(&inflight_gate);
    usleep(20000);

    pthread_mutex_lock(&inflight_gate);
    nested_proceed = 1;
    pthread_cond_broadcast(&inflight_cond);
    pthread_mutex_unlock(&inflight_gate);

    REQUIRE(pthread_join(worker, NULL) == 0);
    REQUIRE(pthread_join(quiescer, NULL) == 0);
    return 0;
}

static void *mem_free_worker(void *arg) {
    CUdeviceptr ptr = *(const CUdeviceptr *)arg;
    (void)cuMemFree_v2(ptr);
    return NULL;
}

/* 13 (B3): cuMemFree_v2 on a persistent graph pointer must not split nvml drop
 * from graph_ptr_freed across a module load sample. */
static int test_b3_mem_free_persistent_graph_atomic(void) {
    CUgraph graph = (CUgraph)(uintptr_t)0x501;
    CUgraphNode node = NULL;
    CUgraphExec exec = NULL;
    CUmodule mod = NULL;
    CUDA_MEM_ALLOC_NODE_PARAMS params;
    pthread_t worker;

    memset(&params, 0, sizeof(params));
    params.poolProps.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
    params.poolProps.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    params.poolProps.location.id = TEST_DEV;
    params.bytesize = 128 * MIB;
    REQUIRE(cuGraphAddMemAllocNode(&node, graph, NULL, 0, &params) ==
            CUDA_SUCCESS);
    CUdeviceptr gptr = params.dptr;
    REQUIRE(cuGraphInstantiate(&exec, graph, NULL, NULL, 0) == CUDA_SUCCESS);
    graph_launch_nvml_bytes = 128 * MIB;
    fake_graph_reserved = 128 * MIB;
    REQUIRE(cuGraphLaunch(exec, (CUstream)(uintptr_t)0x2) == CUDA_SUCCESS);
    graph_launch_nvml_bytes = 0;
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 128 * MIB);
    REQUIRE(fake_nvml_used == 128 * MIB);

    pthread_mutex_lock(&inflight_gate);
    b3_pause_in_refresh = 1;
    b3_in_refresh = 0;
    pthread_mutex_unlock(&inflight_gate);
    REQUIRE(pthread_create(&worker, NULL, mem_free_worker, &gptr) == 0);
    pthread_mutex_lock(&inflight_gate);
    while (!b3_in_refresh) {
        pthread_cond_wait(&inflight_cond, &inflight_gate);
    }
    pthread_mutex_unlock(&inflight_gate);

    next_module_size = 64 * MIB;
    native_load_sleep_us = 60000;
    CUresult res = cuModuleLoadData(&mod, "b3_mod");
    native_load_sleep_us = 0;
    REQUIRE(pthread_join(worker, NULL) == 0);
    REQUIRE(res == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 64 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 64 * MIB);
    REQUIRE(cuModuleUnload(mod) == CUDA_SUCCESS);
    return 0;
}

/* 14 (B4): Invalidated cuStreamEndCapture during module load must be gated so
 * its pending-capture refund does not inflate the module charge. */
static int test_b4_end_capture_gated(void) {
    CUstream stream = (CUstream)(uintptr_t)0x1;
    CUdeviceptr ptr = 0;
    CUmodule mod = NULL;

    REQUIRE(cuStreamBeginCapture_v2(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) ==
            CUDA_SUCCESS);
    REQUIRE(allocate_async_raw(&ptr, 128 * MIB, stream) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 128 * MIB);
    REQUIRE(fake_nvml_used == 0);

    next_module_size = 64 * MIB;
    spawn_end_capture_during_load = 1;
    midload_worker_active = 0;
    CUresult res = cuModuleLoadData(&mod, "b4_mod");
    spawn_end_capture_during_load = 0;
    REQUIRE(midload_worker_active == 1);
    REQUIRE(pthread_join(midload_worker, NULL) == 0);
    midload_worker_active = 0;
    REQUIRE(res == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 64 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 64 * MIB);
    REQUIRE(cuModuleUnload(mod) == CUDA_SUCCESS);
    return 0;
}

#if CUDA_VERSION >= 13000
/* 15 (B5): CU_GRAPH_CHILD_GRAPH_OWNERSHIP_MOVE during module load must be
 * gated so its combined-reservation jump does not mask the module charge. */
static int test_b5_child_graph_move_gated(void) {
    CUgraph parent = (CUgraph)(uintptr_t)0x601;
    CUgraph child = (CUgraph)(uintptr_t)0x602;
    CUgraphNode n1 = NULL, n2 = NULL;
    CUmodule mod = NULL;
    CUDA_MEM_ALLOC_NODE_PARAMS params;

    memset(&params, 0, sizeof(params));
    params.poolProps.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
    params.poolProps.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    params.poolProps.location.id = TEST_DEV;
    params.bytesize = 128 * MIB;
    REQUIRE(cuGraphAddMemAllocNode(&n1, parent, NULL, 0, &params) ==
            CUDA_SUCCESS);
    REQUIRE(cuGraphAddMemAllocNode(&n2, child, NULL, 0, &params) ==
            CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 128 * MIB);
    REQUIRE(fake_nvml_used == 0);

    child_move_parent = parent;
    child_move_child = child;
    next_module_size = 64 * MIB;
    spawn_child_move_during_load = 1;
    midload_worker_active = 0;
    CUresult res = cuModuleLoadData(&mod, "b5_mod");
    spawn_child_move_during_load = 0;
    REQUIRE(midload_worker_active == 1);
    REQUIRE(pthread_join(midload_worker, NULL) == 0);
    midload_worker_active = 0;
    REQUIRE(res == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 64 * MIB);
    REQUIRE(cuModuleUnload(mod) == CUDA_SUCCESS);
    return 0;
}
#endif

int check_oom(void);

static void *check_oom_worker(void *arg) {
    (void)arg;
    (void)check_oom();
    return NULL;
}

static void *async_alloc_free_worker(void *arg) {
    CUstream s = (CUstream)(uintptr_t)0x1;
    CUdeviceptr ptr = 0;
    (void)arg;
    return (void *)(uintptr_t)(allocate_async_raw(&ptr, 4 * MIB, s) != CUDA_SUCCESS ||
                               free_raw_async(ptr, s) != CUDA_SUCCESS);
}

/* #458: a slow load must not hold stream-ordered alloc and free in other
 * threads for its whole length. */
static int test_async_alloc_not_held_by_slow_load(void) {
    CUmodule mod = NULL;

    next_module_size = 64 * MIB;
    during_load = async_alloc_free_worker;
    REQUIRE(cuModuleLoadData(&mod, "slow_jit") == CUDA_SUCCESS);
    REQUIRE(during_load_ok);
    REQUIRE(current_module_size() == 64 * MIB);
    REQUIRE(cuModuleUnload(mod) == CUDA_SUCCESS);
    return 0;
}

static void *stream_sync_worker(void *arg) {
    (void)arg;
    return (void *)(uintptr_t)(cuStreamSynchronize((CUstream)(uintptr_t)0x2) != CUDA_SUCCESS);
}

/* Cached pool memory given back at a sync during a load leaves the module's
 * charge as it is. */
static int test_pool_release_during_load(void) {
    CUstream s = (CUstream)(uintptr_t)0x2;
    CUdeviceptr ptr = 0;
    CUmodule mod = NULL;

    REQUIRE(allocate_async_raw(&ptr, 32 * MIB, s) == CUDA_SUCCESS);
    REQUIRE(free_raw_async(ptr, s) == CUDA_SUCCESS);
    sync_releases_pool = 1;
    next_module_size = 64 * MIB;
    during_load = stream_sync_worker;
    REQUIRE(cuModuleLoadData(&mod, "pool_release") == CUDA_SUCCESS);
    REQUIRE(during_load_ok);
    REQUIRE(current_module_size() == 64 * MIB);
    REQUIRE(cuModuleUnload(mod) == CUDA_SUCCESS);
    return 0;
}

/* A cuMemAlloc block freed with cuMemFreeAsync during a load is refunded at
 * once, but the driver can keep it past the load. */
static int test_nonpool_free_during_load(void) {
    CUdeviceptr ptr = 0x5000000;
    CUmodule mod = NULL;
    void *worker_ret = NULL;

    REQUIRE(reserve_device_memory(TEST_DEV, 32 * MIB) == CUDA_SUCCESS);
    REQUIRE(add_chunk_only(ptr, 32 * MIB, TEST_DEV) == 0);
    fake_nvml_used += 32 * MIB;
    next_module_size = 64 * MIB;
    spawn_async_free_during_load = ptr;
    CUresult res = cuModuleLoadData(&mod, "nonpool_free");
    spawn_async_free_during_load = 0;
    REQUIRE(pthread_join(midload_worker, &worker_ret) == 0 && worker_ret == NULL);
    fake_nvml_used -= 32 * MIB;
    REQUIRE(res == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 64 * MIB);
    REQUIRE(cuModuleUnload(mod) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);
    return 0;
}

/* 16 (B6): check_oom() trimming retained graph pool must stay inside
 * memory_op_enter so trim and rebalance cannot split across a module sample. */
static int test_b6_check_oom_trim_atomic(void) {
    CUgraph graph = (CUgraph)(uintptr_t)0x701;
    CUgraphNode n1 = NULL, n2 = NULL;
    CUgraphExec exec = NULL;
    CUmodule mod = NULL;
    CUDA_MEM_ALLOC_NODE_PARAMS params;
    pthread_t worker;

    memset(&params, 0, sizeof(params));
    params.poolProps.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
    params.poolProps.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    params.poolProps.location.id = TEST_DEV;
    params.bytesize = 128 * MIB;
    REQUIRE(cuGraphAddMemAllocNode(&n1, graph, NULL, 0, &params) ==
            CUDA_SUCCESS);
    REQUIRE(cuGraphAddMemFreeNode(&n2, graph, &n1, 1, params.dptr) ==
            CUDA_SUCCESS);
    REQUIRE(cuGraphInstantiate(&exec, graph, NULL, NULL, 0) == CUDA_SUCCESS);
    graph_launch_nvml_bytes = 128 * MIB;
    fake_graph_reserved = 128 * MIB;
    REQUIRE(cuGraphLaunch(exec, (CUstream)(uintptr_t)0x2) == CUDA_SUCCESS);
    graph_launch_nvml_bytes = 0;
    /* Destroy graph/exec so only retained driver pool backing remains (128 MiB). */
    REQUIRE(cuGraphExecDestroy(exec) == CUDA_SUCCESS);
    REQUIRE(cuGraphDestroy(graph) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 128 * MIB);

    /* Push usage over 512 MiB so check_oom() trims the 128 MiB graph pool. */
    add_gpu_device_memory_usage(getpid(), TEST_DEV, 400 * MIB, 2);
    fake_nvml_used += 400 * MIB;
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 528 * MIB);

    pthread_mutex_lock(&inflight_gate);
    b6_pause_in_trim = 1;
    b6_in_trim = 0;
    pthread_mutex_unlock(&inflight_gate);
    REQUIRE(pthread_create(&worker, NULL, check_oom_worker, NULL) == 0);
    pthread_mutex_lock(&inflight_gate);
    while (!b6_in_trim) {
        pthread_cond_wait(&inflight_cond, &inflight_gate);
    }
    pthread_mutex_unlock(&inflight_gate);

    /* 400 MiB data + 64 MiB module = 464 MiB <= 512 MiB; an ungated trim
     * inflates the sample to 192 MiB and causes a spurious OOM. */
    next_module_size = 64 * MIB;
    native_load_sleep_us = 60000;
    CUresult res = cuModuleLoadData(&mod, "b6_mod");
    native_load_sleep_us = 0;
    REQUIRE(pthread_join(worker, NULL) == 0);
    REQUIRE(res == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 64 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 464 * MIB);
    REQUIRE(cuModuleUnload(mod) == CUDA_SUCCESS);
    return 0;
}

static int check_pre_load_sample(int fail, int expected_warnings) {
    CUmodule mod = NULL;
    FILE *log = tmpfile();
    int saved_stderr = dup(STDERR_FILENO);
    REQUIRE(log != NULL && saved_stderr >= 0);
    REQUIRE(dup2(fileno(log), STDERR_FILENO) >= 0);
    fail_next_nvml_sample = fail;
    CUresult res = cuModuleLoadData(&mod, "ptx");
    fflush(stderr);
    REQUIRE(dup2(saved_stderr, STDERR_FILENO) >= 0);
    close(saved_stderr);

    int warnings = 0;
    char line[512];
    rewind(log);
    while (fgets(line, sizeof(line), log) != NULL) {
        if (strstr(line, "failed to sample pre-load GPU memory on dev=0") != NULL) {
            warnings++;
        }
    }
    fclose(log);
    REQUIRE(warnings == expected_warnings);
    REQUIRE(res == CUDA_SUCCESS && mod != NULL);
    REQUIRE(current_module_size() == (fail ? 0 : next_module_size));
    REQUIRE(cuModuleUnload(mod) == CUDA_SUCCESS);
    return 0;
}

#if CUDA_VERSION >= 12000
static size_t library_charge(void) {
    return (size_t)current_module_size();
}

static void reset_fake_libraries(void) {
    lib_load_size = 0;
    lib_first_use_size = 0;
    lib_unload_calls = 0;
    lib_global_size = 0;
    fail_sample_after_launch = 0;
    fail_sample_after_lib_load = 0;
    fail_pool_snapshot_until_load = 0;
    fail_pool_snapshot_reads = 0;
    fail_next_library_unload = 0;
    launch_calls = 0;
    kernel_get_function_calls = 0;
    next_launch_result = CUDA_SUCCESS;
    nvml_sample_calls = 0;
    first_use_sleep_us = 0;
}

/* L1: eager cuLibraryLoadData / cuLibraryLoadFromFile charge what they place
 * and cuLibraryUnload gives it back. */
static int test_l1_eager_library_load(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    reset_fake_libraries();
    current_ctx = (CUcontext)(uintptr_t)0x100;
    CUlibrary a = NULL, b = NULL;
    lib_load_size = 64 * MIB;
    REQUIRE(cuLibraryLoadData(&a, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    lib_load_size = 32 * MIB;
    REQUIRE(cuLibraryLoadFromFile(&b, "k.cubin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(a != NULL && b != NULL);
    REQUIRE(library_charge() == 96 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 96 * MIB);
    REQUIRE(cuLibraryUnload(a) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 32 * MIB);
    REQUIRE(cuLibraryUnload(b) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);
    /* A failed unload refunds nothing. */
    REQUIRE(cuLibraryUnload(a) == CUDA_ERROR_INVALID_HANDLE);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);
    return 0;
}

/* L2: an eager load past the limit is undone and reported as OOM, like a
 * module load. */
static int test_l2_eager_library_over_limit(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    reset_fake_libraries();
    current_ctx = (CUcontext)(uintptr_t)0x100;
    CUlibrary lib = (CUlibrary)(uintptr_t)0xdead;
    lib_load_size = 600 * MIB;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) ==
            CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(lib == NULL);
    REQUIRE(lib_unload_calls == 1);
    REQUIRE(fake_nvml_used == 0);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);
    return 0;
}

/* L3: with lazy loading nothing is placed at load; the first launch of the
 * kernel in a context places the library there and is charged once.  Later
 * launches are not sampled again. */
static int test_l3_lazy_first_launch(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    reset_fake_libraries();
    current_ctx = (CUcontext)(uintptr_t)0x100;
    CUlibrary lib = NULL;
    CUkernel k = NULL;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryGetKernel(&k, lib, "touch") == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);

    lib_first_use_size = 96 * MIB;
    REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 96 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 96 * MIB);

    int samples = nvml_sample_calls;
    for (int i = 0; i < 100; i++) {
        REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) ==
                CUDA_SUCCESS);
    }
    REQUIRE(nvml_sample_calls == samples);
    REQUIRE(launch_calls == 101);
    REQUIRE(library_charge() == 96 * MIB);

    /* The charge now counts against the limit. */
    REQUIRE(reserve_device_memory(TEST_DEV, 450 * MIB) == CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(reserve_device_memory(TEST_DEV, 400 * MIB) == 0);
    release_device_memory(TEST_DEV, 400 * MIB);

    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);
    REQUIRE(fake_nvml_used == 0);
    return 0;
}

/* L4: cuLaunchKernelEx and cuLaunchCooperativeKernel take the same path, and
 * so does a per-thread-stream launch. */
static int test_l4_other_launch_entry_points(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    reset_fake_libraries();
    current_ctx = (CUcontext)(uintptr_t)0x100;
    CUlibrary l1 = NULL, l2 = NULL, l3 = NULL;
    CUkernel k1 = NULL, k2 = NULL, k3 = NULL;
    REQUIRE(cuLibraryLoadData(&l1, "a", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryLoadData(&l2, "b", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryLoadData(&l3, "c", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryGetKernel(&k1, l1, "k") == CUDA_SUCCESS);
    REQUIRE(cuLibraryGetKernel(&k2, l2, "k") == CUDA_SUCCESS);
    REQUIRE(cuLibraryGetKernel(&k3, l3, "k") == CUDA_SUCCESS);
    lib_first_use_size = 16 * MIB;
    CUlaunchConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.gridDimX = cfg.gridDimY = cfg.gridDimZ = 1;
    cfg.blockDimX = cfg.blockDimY = cfg.blockDimZ = 1;
    REQUIRE(cuLaunchKernelEx(&cfg, (CUfunction)k1, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 16 * MIB);
    REQUIRE(cuLaunchCooperativeKernel((CUfunction)k2, 1, 1, 1, 1, 1, 1, 0, NULL, NULL) ==
            CUDA_SUCCESS);
    REQUIRE(library_charge() == 32 * MIB);
    REQUIRE(cuLaunchKernel_ptsz((CUfunction)k3, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) ==
            CUDA_SUCCESS);
    REQUIRE(library_charge() == 48 * MIB);
    REQUIRE(cuLibraryUnload(l1) == CUDA_SUCCESS);
    REQUIRE(cuLibraryUnload(l2) == CUDA_SUCCESS);
    REQUIRE(cuLibraryUnload(l3) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);
    return 0;
}

/* L5: the driver API path places the library at cuKernelGetFunction; the
 * returned CUfunction is then an ordinary function, not sampled again. */
static int test_l5_kernel_get_function(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    reset_fake_libraries();
    current_ctx = (CUcontext)(uintptr_t)0x100;
    CUlibrary lib = NULL;
    CUkernel k = NULL;
    CUfunction f = NULL;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryGetKernel(&k, lib, "touch") == CUDA_SUCCESS);
    lib_first_use_size = 128 * MIB;
    REQUIRE(cuKernelGetFunction(&f, k) == CUDA_SUCCESS && f == FUNCTION_OF(k));
    REQUIRE(library_charge() == 128 * MIB);
    int samples = nvml_sample_calls;
    REQUIRE(cuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(cuKernelGetFunction(&f, k) == CUDA_SUCCESS);
    REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(nvml_sample_calls == samples);
    REQUIRE(library_charge() == 128 * MIB);
    REQUIRE(fake_nvml_used == 128 * MIB);
    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);
    REQUIRE(fake_nvml_used == 0);
    return 0;
}

/* L6: memory placed lazily past the limit cannot be taken back, so the launch
 * still succeeds, the memory is charged, and the next allocation is refused. */
static int test_l6_lazy_past_limit_is_charged(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    reset_fake_libraries();
    current_ctx = (CUcontext)(uintptr_t)0x100;
    CUlibrary lib = NULL;
    CUkernel k = NULL;
    REQUIRE(reserve_device_memory(TEST_DEV, 400 * MIB) == 0);
    fake_nvml_used += 400 * MIB;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryGetKernel(&k, lib, "touch") == CUDA_SUCCESS);
    lib_first_use_size = 200 * MIB;
    REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(lib_unload_calls == 0);
    REQUIRE(library_charge() == 200 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 600 * MIB);
    REQUIRE(reserve_device_memory(TEST_DEV, 1 * MIB) == CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 400 * MIB);
    release_device_memory(TEST_DEV, 400 * MIB);
    fake_nvml_used -= 400 * MIB;
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);
    return 0;
}

/* L7: each context gets its own first use and charge; destroying a context
 * refunds what was placed in it, and unload refunds the rest. */
static int test_l7_per_context_and_teardown(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    reset_fake_libraries();
    CUcontext ctx_a = (CUcontext)(uintptr_t)0x100;
    CUcontext ctx_b = (CUcontext)(uintptr_t)0x200;
    current_ctx = ctx_a;
    CUlibrary lib = NULL;
    CUkernel k = NULL;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryGetKernel(&k, lib, "touch") == CUDA_SUCCESS);
    lib_first_use_size = 64 * MIB;
    REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    current_ctx = ctx_b;
    REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    /* A repeat launch puts the use in this thread's cache of uses seen. */
    REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 128 * MIB);

    REQUIRE(cuCtxDestroy_v2(ctx_b) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 64 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 64 * MIB);

    /* A new context at the same address is a first use again. */
    current_ctx = ctx_b;
    REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 128 * MIB);

    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);
    REQUIRE(fake_nvml_used == 0);

    /* After unload the kernel handle is forgotten: a launch of a stale handle
     * is passed through and never sampled. */
    current_ctx = (CUcontext)(uintptr_t)0x300;
    int samples = nvml_sample_calls;
    (void)cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL);
    REQUIRE(nvml_sample_calls == samples);
    return 0;
}

/* L8: a failed launch is not marked used and charges nothing; the next
 * successful one is the first use.  Launches of ordinary functions and of
 * launches with no current context are never sampled. */
static int test_l8_failed_and_unrelated_launches(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    reset_fake_libraries();
    current_ctx = (CUcontext)(uintptr_t)0x100;
    CUlibrary lib = NULL;
    CUkernel k = NULL;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryGetKernel(&k, lib, "touch") == CUDA_SUCCESS);
    lib_first_use_size = 32 * MIB;
    next_launch_result = CUDA_ERROR_INVALID_VALUE;
    REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) ==
            CUDA_ERROR_INVALID_VALUE);
    REQUIRE(library_charge() == 0);
    next_launch_result = CUDA_SUCCESS;
    REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 32 * MIB);

    int samples = nvml_sample_calls;
    REQUIRE(cuLaunchKernel((CUfunction)(uintptr_t)0x5000, 1, 1, 1, 1, 1, 1, 0, NULL, NULL,
                           NULL) == CUDA_SUCCESS);
    current_ctx = NULL;
    (void)cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL);
    REQUIRE(nvml_sample_calls == samples);
    current_ctx = (CUcontext)(uintptr_t)0x100;
    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);
    return 0;
}

typedef struct {
    CUkernel kernel;
    int rc;
} lazy_race_arg_t;

static void *lazy_race_worker(void *arg) {
    lazy_race_arg_t *a = (lazy_race_arg_t *)arg;
    for (int i = 0; i < 200; i++) {
        if (cuLaunchKernel((CUfunction)a->kernel, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) !=
            CUDA_SUCCESS) {
            a->rc = 1;
        }
    }
    return NULL;
}

/* L9: many threads racing on the first launch charge the kernel exactly once. */
static int test_l9_concurrent_first_launch(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    reset_fake_libraries();
    current_ctx = (CUcontext)(uintptr_t)0x100;
    CUlibrary lib = NULL;
    CUkernel k = NULL;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryGetKernel(&k, lib, "touch") == CUDA_SUCCESS);
    lib_first_use_size = 48 * MIB;
    /* The first placement is slow, so the other threads are already waiting
     * for the load lock when it finishes; they must not sample again. */
    first_use_sleep_us = 50000;
    int samples = nvml_sample_calls;
    pthread_t threads[8];
    lazy_race_arg_t args[8];
    for (int i = 0; i < 8; i++) {
        args[i] = (lazy_race_arg_t){k, 0};
        REQUIRE(pthread_create(&threads[i], NULL, lazy_race_worker, &args[i]) == 0);
    }
    for (int i = 0; i < 8; i++) {
        REQUIRE(pthread_join(threads[i], NULL) == 0);
        REQUIRE(args[i].rc == 0);
    }
    REQUIRE(nvml_sample_calls == samples + 2);
    REQUIRE(library_charge() == 48 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 48 * MIB);
    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);
    return 0;
}

/* L10: eager load into a context, then the kernel's first launch there finds
 * nothing new to place and adds no second charge. */
static int test_l10_eager_then_launch_no_double_charge(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    reset_fake_libraries();
    current_ctx = (CUcontext)(uintptr_t)0x100;
    CUlibrary lib = NULL;
    CUkernel k = NULL;
    lib_load_size = 80 * MIB;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryGetKernel(&k, lib, "touch") == CUDA_SUCCESS);
    REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 80 * MIB);
    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);
    return 0;
}

/* L12: a CUkernel launched on a stream runs in the stream's context, so its
 * first use there is charged to that context even when another context, or
 * none, is current. */
static int test_l12_launch_uses_stream_context(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    reset_fake_libraries();
    CUcontext ctx_a = (CUcontext)(uintptr_t)0x100;
    CUcontext ctx_b = (CUcontext)(uintptr_t)0x200;
    current_ctx = ctx_a;
    other_stream_ctx = ctx_b;
    CUlibrary lib = NULL;
    CUkernel k = NULL;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryGetKernel(&k, lib, "touch") == CUDA_SUCCESS);
    lib_first_use_size = 64 * MIB;
    REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 64 * MIB);

    REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, OTHER_CTX_STREAM, NULL, NULL) ==
            CUDA_SUCCESS);
    REQUIRE(library_charge() == 128 * MIB);
    REQUIRE(fake_nvml_used == 128 * MIB);
    REQUIRE(current_ctx == ctx_a && pushed_depth == 0);
    int samples = nvml_sample_calls;
    REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, OTHER_CTX_STREAM, NULL, NULL) ==
            CUDA_SUCCESS);
    REQUIRE(nvml_sample_calls == samples);

    /* With no current context the stream still names one. */
    REQUIRE(cuCtxDestroy_v2(ctx_b) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 64 * MIB);
    current_ctx = NULL;
    REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, OTHER_CTX_STREAM, NULL, NULL) ==
            CUDA_SUCCESS);
    REQUIRE(library_charge() == 128 * MIB);
    REQUIRE(current_ctx == NULL && pushed_depth == 0);

    current_ctx = ctx_a;
    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);
    REQUIRE(fake_nvml_used == 0);
    return 0;
}

#if CUDA_VERSION >= 12040
/* L13: kernels found with cuLibraryEnumerateKernels are accounted like those
 * from cuLibraryGetKernel. */
static int test_l13_enumerated_kernels(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    reset_fake_libraries();
    current_ctx = (CUcontext)(uintptr_t)0x100;
    CUlibrary lib = NULL;
    CUkernel k = NULL;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryEnumerateKernels(&k, 1, lib) == CUDA_SUCCESS);
    lib_first_use_size = 64 * MIB;
    REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 64 * MIB);
    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);
    REQUIRE(fake_nvml_used == 0);

    /* A buffer larger than B's kernel count still holds A's kernel after B
     * is enumerated into it. That entry stays A's, so the memory its first
     * use places is refunded when A is unloaded. */
    CUlibrary a = NULL, b = NULL;
    CUkernel buf[2] = {NULL, NULL};
    REQUIRE(cuLibraryLoadData(&a, "a", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryLoadData(&b, "b", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryEnumerateKernels(&buf[1], 1, a) == CUDA_SUCCESS);
    CUkernel saved = buf[1];
    REQUIRE(cuLibraryEnumerateKernels(buf, 2, b) == CUDA_SUCCESS);
    REQUIRE(buf[1] == saved);
    REQUIRE(cuLaunchKernel((CUfunction)saved, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) ==
            CUDA_SUCCESS);
    REQUIRE(library_charge() == 64 * MIB);
    REQUIRE(cuLibraryUnload(a) == CUDA_SUCCESS);
    REQUIRE(fake_nvml_used == 0);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);
    REQUIRE(cuLibraryUnload(b) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);
    return 0;
}
#endif

/* L14: an eager load is placed in every context of the device and charged
 * to each in equal parts, so destroying one context gives back only its part
 * and the memory it freed can be allocated again. */
static int test_l14_eager_load_split_among_contexts(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 1536 * MIB) == 0);
    reset_fake_libraries();
    primary_refcount = 0;
    fake_loading_mode = CU_MODULE_EAGER_LOADING;
    CUcontext a = NULL, b = NULL;
    REQUIRE(cuCtxCreate_v2(&a, 0, TEST_DEV) == CUDA_SUCCESS);
    REQUIRE(cuCtxCreate_v2(&b, 0, TEST_DEV) == CUDA_SUCCESS);
    REQUIRE(current_ctx == b);

    CUlibrary lib = NULL;
    lib_load_size = 512 * MIB;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(fake_nvml_used == 1024 * MIB);
    REQUIRE(library_charge() == 1024 * MIB);

    REQUIRE(cuCtxDestroy_v2(a) == CUDA_SUCCESS);
    REQUIRE(fake_nvml_used == 512 * MIB);
    REQUIRE(library_charge() == 512 * MIB);
    current_ctx = b;
    CUmodule mod = NULL;
    next_module_size = 640 * MIB;
    REQUIRE(cuModuleLoad(&mod, "after.cubin") == CUDA_SUCCESS && mod != NULL);
    REQUIRE(cuModuleUnload(mod) == CUDA_SUCCESS);

    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    REQUIRE(fake_nvml_used == 0);

    /* A is gone, so a later load is placed in B alone and B holds all of it. */
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 512 * MIB);
    REQUIRE(cuCtxDestroy_v2(b) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    REQUIRE(fake_nvml_used == 0);
    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);
    return 0;
}

/* L15: destroying the context the load ran in gives back only its part too,
 * and an active primary context gets a part like any other. */
static int test_l15_eager_load_destroy_loading_context(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 2048 * MIB) == 0);
    reset_fake_libraries();
    primary_refcount = 0;
    fake_loading_mode = CU_MODULE_EAGER_LOADING;
    CUcontext p = NULL, a = NULL, b = NULL;
    REQUIRE(cuDevicePrimaryCtxRetain(&p, TEST_DEV) == CUDA_SUCCESS && p == primary_ctx);
    REQUIRE(cuCtxCreate_v2(&a, 0, TEST_DEV) == CUDA_SUCCESS);
    REQUIRE(cuCtxCreate_v2(&b, 0, TEST_DEV) == CUDA_SUCCESS);

    CUlibrary lib = NULL;
    lib_load_size = 256 * MIB;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(fake_nvml_used == 768 * MIB);
    REQUIRE(library_charge() == 768 * MIB);
    REQUIRE(cuCtxDestroy_v2(b) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 512 * MIB);
    REQUIRE(cuCtxDestroy_v2(a) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 256 * MIB);
    REQUIRE(fake_nvml_used == library_charge());
    current_ctx = p;
    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    REQUIRE(fake_nvml_used == 0);
    return 0;
}

/* L16: with lazy loading a load is not split: what it placed stays charged to
 * its own context when another context goes away. */
static int test_l16_lazy_load_not_split(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 1024 * MIB) == 0);
    reset_fake_libraries();
    primary_refcount = 0;
    fake_loading_mode = CU_MODULE_LAZY_LOADING;
    CUcontext a = NULL, b = NULL;
    REQUIRE(cuCtxCreate_v2(&a, 0, TEST_DEV) == CUDA_SUCCESS);
    REQUIRE(cuCtxCreate_v2(&b, 0, TEST_DEV) == CUDA_SUCCESS);
    CUlibrary lib = NULL;
    lib_load_size = 64 * MIB;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 64 * MIB);
    REQUIRE(cuCtxDestroy_v2(a) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 64 * MIB);
    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    REQUIRE(cuCtxDestroy_v2(b) == CUDA_SUCCESS);
    return 0;
}

/* Runs fn in a fresh process for n = 1..max; fn arms malloc_fail_in with
 * sweep_n, so each run fails a different allocation. */
static int sweep_n;
static int sweep_alloc_failures(int (*fn)(void), int max, const char *name) {
    int fails = 0;
    for (sweep_n = 1; sweep_n <= max; sweep_n++) {
        char label[96];
        snprintf(label, sizeof(label), "%s (allocation %d fails)", name, sweep_n);
        fails += run_isolated_case(fn, label);
    }
    return fails;
}

/* L17: whichever allocation fails during an eager load into two contexts,
 * the load is either charged with each context holding its own part, or
 * refused and rolled back with nothing left charged. */
static int eager_split_alloc_case(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 2048 * MIB) == 0);
    reset_fake_libraries();
    primary_refcount = 0;
    fake_loading_mode = CU_MODULE_EAGER_LOADING;
    CUcontext a = NULL, b = NULL;
    REQUIRE(cuCtxCreate_v2(&a, 0, TEST_DEV) == CUDA_SUCCESS);
    REQUIRE(cuCtxCreate_v2(&b, 0, TEST_DEV) == CUDA_SUCCESS);
    CUlibrary lib = NULL;
    lib_load_size = 256 * MIB;
    atomic_store(&malloc_fail_in, sweep_n);
    CUresult res = cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0);
    atomic_store(&malloc_fail_in, 0);
    if (res != CUDA_SUCCESS) {
        REQUIRE(lib == NULL);
        REQUIRE(library_charge() == 0);
        REQUIRE(fake_nvml_used == 0);
        return 0;
    }
    REQUIRE(library_charge() == 512 * MIB);
    REQUIRE(cuCtxDestroy_v2(a) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 256 * MIB);
    REQUIRE(fake_nvml_used == 256 * MIB);
    current_ctx = b;
    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    return 0;
}

/* L18: an eager load with no current context is still placed in the
 * contexts that exist, so it is charged to them. */
static int test_l18_eager_load_without_current_context(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 1024 * MIB) == 0);
    reset_fake_libraries();
    primary_refcount = 0;
    fake_loading_mode = CU_MODULE_EAGER_LOADING;
    CUcontext a = NULL, b = NULL;
    REQUIRE(cuCtxCreate_v2(&a, 0, TEST_DEV) == CUDA_SUCCESS);
    REQUIRE(cuCtxCreate_v2(&b, 0, TEST_DEV) == CUDA_SUCCESS);
    current_ctx = NULL;
    CUlibrary lib = NULL;
    lib_load_size = 128 * MIB;
    REQUIRE(cuLibraryLoadFromFile(&lib, "k.cubin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(fake_nvml_used == 256 * MIB);
    REQUIRE(library_charge() == 256 * MIB);
    REQUIRE(cuCtxDestroy_v2(a) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 128 * MIB);
    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    REQUIRE(fake_nvml_used == 0);
    REQUIRE(cuCtxDestroy_v2(b) == CUDA_SUCCESS);
    return 0;
}

/* L19: a context created after an eager load receives the library too, and
 * is charged its part, which its teardown or the unload gives back. */
static int test_l19_eager_library_in_later_context(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 1024 * MIB) == 0);
    reset_fake_libraries();
    primary_refcount = 0;
    fake_loading_mode = CU_MODULE_EAGER_LOADING;
    CUcontext a = NULL, b = NULL, c = NULL;
    REQUIRE(cuCtxCreate_v2(&a, 0, TEST_DEV) == CUDA_SUCCESS);
    CUlibrary lib = NULL;
    lib_load_size = 256 * MIB;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 256 * MIB);
    REQUIRE(cuCtxCreate_v2(&b, 0, TEST_DEV) == CUDA_SUCCESS);
    REQUIRE(fake_nvml_used == 512 * MIB);
    REQUIRE(library_charge() == 512 * MIB);
    REQUIRE(cuCtxDestroy_v2(b) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 256 * MIB);
    REQUIRE(cuCtxCreate_v2(&c, 0, TEST_DEV) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 512 * MIB);
    REQUIRE(cuCtxDestroy_v2(a) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 256 * MIB);
    REQUIRE(fake_nvml_used == library_charge());
    current_ctx = c;
    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    REQUIRE(fake_nvml_used == 0);
    /* An unloaded library is not charged to contexts created later. */
    REQUIRE(cuCtxCreate_v2(&b, 0, TEST_DEV) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    REQUIRE(cuCtxDestroy_v2(b) == CUDA_SUCCESS);
    REQUIRE(cuCtxDestroy_v2(c) == CUDA_SUCCESS);
    return 0;
}

/* An eager load in a green context belongs to its primary context, so a
 * context created after it is charged a part of its own, not half of one. */
static int test_green_eager_library_in_later_context(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 1024 * MIB) == 0);
    reset_fake_libraries();
    primary_refcount = 0;
    fake_loading_mode = CU_MODULE_EAGER_LOADING;
    CUcontext primary = NULL, b = NULL;
    CUcontext green = (CUcontext)(uintptr_t)0x3c0;
    cuuint64_t green_id = (cuuint64_t)(uintptr_t)green;
    REQUIRE(cuDevicePrimaryCtxRetain(&primary, TEST_DEV) == CUDA_SUCCESS);
    REQUIRE(chunk_green_context(green, green_id, TEST_DEV) == 0);
    current_ctx = green;
    CUlibrary lib = NULL;
    lib_load_size = 96 * MIB;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 96 * MIB);
    REQUIRE(cuCtxCreate_v2(&b, 0, TEST_DEV) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 192 * MIB);
    REQUIRE(cuCtxDestroy_v2(b) == CUDA_SUCCESS);
    current_ctx = primary;
    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    chunk_green_context_destroyed(green, green_id);
    REQUIRE(cuDevicePrimaryCtxRelease_v2(TEST_DEV) == CUDA_SUCCESS);
    return 0;
}

/* L20: if the sample after a first launch fails, the use keeps its baseline
 * and the next launch charges what the first one placed.  A failed sample
 * before the launch leaves nothing to measure from, so it is not retried. */
static int test_l20_failed_sample_after_first_use(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    reset_fake_libraries();
    current_ctx = (CUcontext)(uintptr_t)0x100;
    CUlibrary lib = NULL;
    CUkernel k = NULL;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryGetKernel(&k, lib, "touch") == CUDA_SUCCESS);
    lib_first_use_size = 96 * MIB;
    fail_sample_after_launch = 1;
    REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 96 * MIB);
    int samples = nvml_sample_calls;
    REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(nvml_sample_calls == samples);

    current_ctx = (CUcontext)(uintptr_t)0x200;
    fail_next_nvml_sample = 1;
    REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    samples = nvml_sample_calls;
    REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(nvml_sample_calls == samples);
    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    return 0;
}

/* L21: whichever allocation fails around a first launch, what the launch
 * placed is either charged and refunded at unload, or the launch is refused
 * before anything is placed. */
static int first_use_alloc_case(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    reset_fake_libraries();
    current_ctx = (CUcontext)(uintptr_t)0x100;
    CUlibrary lib = NULL;
    CUkernel k = NULL;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryGetKernel(&k, lib, "touch") == CUDA_SUCCESS);
    lib_first_use_size = 64 * MIB;
    atomic_store(&malloc_fail_in, sweep_n);
    CUresult res = cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL);
    atomic_store(&malloc_fail_in, 0);
    if (res != CUDA_SUCCESS) {
        REQUIRE(res == CUDA_ERROR_OUT_OF_MEMORY);
        REQUIRE(launch_calls == 0);
        REQUIRE(fake_nvml_used == 0);
        REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) ==
                CUDA_SUCCESS);
    }
    REQUIRE(library_charge() == 64 * MIB);
    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);
    return 0;
}

/* L22: with lazy loading the first global lookup of a library in a context
 * places its globals there; it is charged once per context, a later kernel
 * launch is not charged for it again, and unload gives it back. */
static int test_l22_library_global_lookup(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    reset_fake_libraries();
    CUcontext a = (CUcontext)(uintptr_t)0x100, b = (CUcontext)(uintptr_t)0x200;
    current_ctx = a;
    CUlibrary lib = NULL;
    CUkernel k = NULL;
    CUdeviceptr ptr = 0;
    size_t bytes = 0;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    lib_global_size = 32 * MIB;
    REQUIRE(cuLibraryGetGlobal(&ptr, &bytes, lib, "g") == CUDA_SUCCESS && ptr != 0);
    REQUIRE(library_charge() == 32 * MIB);
    int samples = nvml_sample_calls;
    REQUIRE(cuLibraryGetGlobal(&ptr, &bytes, lib, "g") == CUDA_SUCCESS);
    REQUIRE(nvml_sample_calls == samples);

    REQUIRE(cuLibraryGetKernel(&k, lib, "touch") == CUDA_SUCCESS);
    lib_first_use_size = 64 * MIB;
    REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 96 * MIB);

    current_ctx = b;
    REQUIRE(cuLibraryGetGlobal(&ptr, &bytes, lib, "g") == CUDA_SUCCESS);
    REQUIRE(library_charge() == 128 * MIB);
    REQUIRE(fake_nvml_used == library_charge());
    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    REQUIRE(fake_nvml_used == 0);
    return 0;
}

static uint64_t module_size_on(int dev) {
    shrreg_proc_slot_t *slot = find_proc_by_hostpid(getpid());
    return slot == NULL ? UINT64_MAX
                        : atomic_load_explicit(&slot->used[dev].module_size, memory_order_acquire);
}

/* L23: an eager load into more than 64 contexts gives each its own part, so
 * destroying all but the loading context leaves exactly one part. */
static int test_l23_eager_load_many_contexts(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 4096 * MIB) == 0);
    reset_fake_libraries();
    primary_refcount = 0;
    fake_loading_mode = CU_MODULE_EAGER_LOADING;
    CUcontext ctx[70];
    for (int i = 0; i < 70; i++) {
        REQUIRE(cuCtxCreate_v2(&ctx[i], 0, TEST_DEV) == CUDA_SUCCESS);
    }
    CUlibrary lib = NULL;
    lib_load_size = 1 * MIB;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 70 * MIB);
    for (int i = 0; i < 69; i++) {
        REQUIRE(cuCtxDestroy_v2(ctx[i]) == CUDA_SUCCESS);
    }
    REQUIRE(library_charge() == 1 * MIB);
    REQUIRE(fake_nvml_used == 1 * MIB);
    current_ctx = ctx[69];
    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    return 0;
}

/* L24: a context created on a device the eager load did not reach (it had
 * no context then) receives the library too, and is charged the part
 * measured on the other device until it or the library goes away. */
static int test_l24_eager_library_on_other_device(void) {
    REQUIRE(set_current_device_memory_limit(0, 1024 * MIB) == 0);
    REQUIRE(set_current_device_memory_limit(1, 1024 * MIB) == 0);
    CUmodule lib = (CUmodule)(uintptr_t)0x7a000;
    CUcontext a = (CUcontext)(uintptr_t)0xa100, b = (CUcontext)(uintptr_t)0xb100;
    REQUIRE(module_admit_library_load(lib, a, 1, 0, 64 * MIB) == CUDA_SUCCESS);
    REQUIRE(module_size_on(0) == 64 * MIB);
    void *records = NULL;
    REQUIRE(module_context_reserve(1, &records) && records != NULL);
    module_context_placed(b, 2, 1, records);
    REQUIRE(module_size_on(1) == 64 * MIB);
    module_context_destroyed(b, 2);
    REQUIRE(module_size_on(1) == 0);
    REQUIRE(module_size_on(0) == 64 * MIB);
    REQUIRE(module_context_reserve(1, &records));
    module_context_placed(b, 3, 1, records);
    REQUIRE(module_size_on(1) == 64 * MIB);
    module_release_unloaded(lib);
    REQUIRE(module_size_on(0) == 0);
    REQUIRE(module_size_on(1) == 0);
    return 0;
}

/* L25: with eager loading a context is not created while a library load is
 * inside the driver, so its library records match what it receives. */
static void *eager_load_thread(void *arg) {
    current_ctx = (CUcontext)arg;
    CUlibrary lib = NULL;
    CUresult res = cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0);
    return res == CUDA_SUCCESS ? (void *)lib : NULL;
}

static _Atomic int ctx_created_during_load;
static void *create_ctx_thread(void *arg) {
    CUcontext *out = arg;
    CUresult res = cuCtxCreate_v2(out, 0, TEST_DEV);
    atomic_store(&ctx_created_during_load, res == CUDA_SUCCESS ? 1 : -1);
    return NULL;
}

static int test_l25_context_waits_for_eager_load(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 2048 * MIB) == 0);
    reset_fake_libraries();
    primary_refcount = 0;
    fake_loading_mode = CU_MODULE_EAGER_LOADING;
    CUcontext a = NULL, b = NULL;
    REQUIRE(cuCtxCreate_v2(&a, 0, TEST_DEV) == CUDA_SUCCESS);
    lib_load_size = 128 * MIB;
    pthread_mutex_lock(&lib_load_gate);
    lib_load_hold = 1;
    pthread_mutex_unlock(&lib_load_gate);
    pthread_t loader, creator;
    REQUIRE(pthread_create(&loader, NULL, eager_load_thread, a) == 0);
    pthread_mutex_lock(&lib_load_gate);
    while (!lib_load_inside) {
        pthread_cond_wait(&lib_load_cond, &lib_load_gate);
    }
    pthread_mutex_unlock(&lib_load_gate);
    atomic_store(&ctx_created_during_load, 0);
    REQUIRE(pthread_create(&creator, NULL, create_ctx_thread, &b) == 0);
    usleep(100000);
    int early = atomic_load(&ctx_created_during_load);
    pthread_mutex_lock(&lib_load_gate);
    lib_load_hold = 0;
    pthread_cond_broadcast(&lib_load_cond);
    pthread_mutex_unlock(&lib_load_gate);
    void *lib = NULL;
    REQUIRE(pthread_join(loader, &lib) == 0 && lib != NULL);
    REQUIRE(pthread_join(creator, NULL) == 0);
    REQUIRE(early == 0);
    REQUIRE(atomic_load(&ctx_created_during_load) == 1);
    REQUIRE(fake_nvml_used == 256 * MIB);
    REQUIRE(library_charge() == 256 * MIB);
    REQUIRE(cuCtxDestroy_v2(b) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 128 * MIB);
    current_ctx = a;
    REQUIRE(cuLibraryUnload((CUlibrary)lib) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    return 0;
}

/* L26: whichever allocation fails while the primary context is created
 * after an eager load, a refused retain charges nothing and a successful one
 * charges the library part it received. */
static int primary_retain_alloc_case(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 2048 * MIB) == 0);
    reset_fake_libraries();
    primary_refcount = 0;
    fake_loading_mode = CU_MODULE_EAGER_LOADING;
    CUcontext a = NULL, p = NULL;
    REQUIRE(cuCtxCreate_v2(&a, 0, TEST_DEV) == CUDA_SUCCESS);
    CUlibrary lib = NULL;
    lib_load_size = 128 * MIB;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    /* A known context size, so a wrong context charge shows in the usage. */
    extern size_t context_size;
    context_size = 64 * MIB;
    uint64_t before = get_gpu_memory_usage(TEST_DEV);
    atomic_store(&malloc_fail_in, sweep_n);
    CUresult res = cuDevicePrimaryCtxRetain(&p, TEST_DEV);
    atomic_store(&malloc_fail_in, 0);
    if (res != CUDA_SUCCESS) {
        REQUIRE(primary_refcount == 0);
        REQUIRE(get_gpu_memory_usage(TEST_DEV) == before);
        return 0;
    }
    REQUIRE(library_charge() == 256 * MIB);
    REQUIRE(fake_nvml_used == 256 * MIB);
    return 0;
}

/* L27: two first uses on one device whose samples after the launch both
 * fail are each charged to their own context, so destroying one gives back
 * only its own part. */
static int test_l27_pending_uses_on_one_device(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 1024 * MIB) == 0);
    reset_fake_libraries();
    CUcontext a = (CUcontext)(uintptr_t)0x100, b = (CUcontext)(uintptr_t)0x200;
    current_ctx = a;
    CUlibrary lib = NULL;
    CUkernel k = NULL;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryGetKernel(&k, lib, "touch") == CUDA_SUCCESS);
    lib_first_use_size = 96 * MIB;
    fail_sample_after_launch = 1;
    REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    current_ctx = b;
    fail_sample_after_launch = 1;
    REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 96 * MIB);
    REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 192 * MIB);
    REQUIRE(fake_nvml_used == 192 * MIB);
    REQUIRE(cuCtxDestroy_v2(a) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 96 * MIB);
    REQUIRE(fake_nvml_used == 96 * MIB);
    current_ctx = b;
    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    return 0;
}

/* L28: an eager load whose sample after the load fails is charged by the
 * next sample on the device, and split among its contexts as usual. */
static int test_l28_eager_load_failed_sample(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 2048 * MIB) == 0);
    reset_fake_libraries();
    primary_refcount = 0;
    fake_loading_mode = CU_MODULE_EAGER_LOADING;
    CUcontext a = NULL, b = NULL;
    REQUIRE(cuCtxCreate_v2(&a, 0, TEST_DEV) == CUDA_SUCCESS);
    REQUIRE(cuCtxCreate_v2(&b, 0, TEST_DEV) == CUDA_SUCCESS);
    CUlibrary lib = NULL;
    lib_load_size = 128 * MIB;
    fail_sample_after_lib_load = 1;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    CUmodule mod = NULL;
    next_module_size = 32 * MIB;
    REQUIRE(cuModuleLoad(&mod, "next.cubin") == CUDA_SUCCESS && mod != NULL);
    REQUIRE(library_charge() == 288 * MIB);
    REQUIRE(cuModuleUnload(mod) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 256 * MIB);
    REQUIRE(cuCtxDestroy_v2(a) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 128 * MIB);
    current_ctx = b;
    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    REQUIRE(fake_nvml_used == 0);
    return 0;
}

/* L29: a load refused by the limit whose rollback unload fails stays loaded:
 * the caller keeps the handle and the memory stays charged until it unloads
 * it, for an eager and a lazy load alike. */
static int test_l29_failed_rollback_keeps_library(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 256 * MIB) == 0);
    reset_fake_libraries();
    primary_refcount = 0;
    fake_loading_mode = CU_MODULE_EAGER_LOADING;
    CUcontext a = NULL, b = NULL;
    REQUIRE(cuCtxCreate_v2(&a, 0, TEST_DEV) == CUDA_SUCCESS);
    REQUIRE(cuCtxCreate_v2(&b, 0, TEST_DEV) == CUDA_SUCCESS);
    CUlibrary lib = NULL;
    lib_load_size = 192 * MIB;
    fail_next_library_unload = 1;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(lib != NULL);
    REQUIRE(library_charge() == 384 * MIB);
    REQUIRE(library_charge() == fake_nvml_used);
    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);

    fake_loading_mode = CU_MODULE_LAZY_LOADING;
    lib = NULL;
    lib_load_size = 300 * MIB;
    fail_next_library_unload = 1;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(lib != NULL);
    REQUIRE(library_charge() == 300 * MIB);
    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    REQUIRE(fake_nvml_used == 0);
    return 0;
}

/* L30: whichever allocation fails around the first global lookup, either
 * the lookup is refused before the driver places anything, or what it
 * placed is charged. */
static int global_lookup_alloc_case(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    reset_fake_libraries();
    current_ctx = (CUcontext)(uintptr_t)0x100;
    CUlibrary lib = NULL;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    lib_global_size = 32 * MIB;
    CUdeviceptr ptr = 0;
    size_t bytes = 0;
    atomic_store(&malloc_fail_in, sweep_n);
    CUresult res = cuLibraryGetGlobal(&ptr, &bytes, lib, "g");
    atomic_store(&malloc_fail_in, 0);
    if (res != CUDA_SUCCESS) {
        REQUIRE(res == CUDA_ERROR_OUT_OF_MEMORY);
        REQUIRE(fake_nvml_used == 0);
        REQUIRE(cuLibraryGetGlobal(&ptr, &bytes, lib, "g") == CUDA_SUCCESS);
    }
    REQUIRE(library_charge() == 32 * MIB);
    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    return 0;
}

/* L31: with eager loading a context is not destroyed while a library load is
 * inside the driver, so the load's split covers exactly the contexts that
 * hold the library. */
static _Atomic int ctx_destroyed_during_load;
static void *destroy_ctx_thread(void *arg) {
    CUresult res = cuCtxDestroy_v2((CUcontext)arg);
    atomic_store(&ctx_destroyed_during_load, res == CUDA_SUCCESS ? 1 : -1);
    return NULL;
}

static int test_l31_context_destroy_waits_for_eager_load(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 2560 * MIB) == 0);
    reset_fake_libraries();
    primary_refcount = 0;
    fake_loading_mode = CU_MODULE_EAGER_LOADING;
    CUcontext a = NULL, b = NULL, c = NULL, d = NULL;
    REQUIRE(cuCtxCreate_v2(&a, 0, TEST_DEV) == CUDA_SUCCESS);
    REQUIRE(cuCtxCreate_v2(&b, 0, TEST_DEV) == CUDA_SUCCESS);
    REQUIRE(cuCtxCreate_v2(&c, 0, TEST_DEV) == CUDA_SUCCESS);
    REQUIRE(cuCtxCreate_v2(&d, 0, TEST_DEV) == CUDA_SUCCESS);
    lib_load_size = 256 * MIB;
    lib_load_wait_after_place = 1;
    nvml_lag_ctx_free = 1;
    pthread_mutex_lock(&lib_load_gate);
    lib_load_hold = 1;
    pthread_mutex_unlock(&lib_load_gate);
    pthread_t loader, destroyer;
    REQUIRE(pthread_create(&loader, NULL, eager_load_thread, a) == 0);
    pthread_mutex_lock(&lib_load_gate);
    while (!lib_load_inside) {
        pthread_cond_wait(&lib_load_cond, &lib_load_gate);
    }
    pthread_mutex_unlock(&lib_load_gate);
    atomic_store(&ctx_destroyed_during_load, 0);
    REQUIRE(pthread_create(&destroyer, NULL, destroy_ctx_thread, d) == 0);
    usleep(100000);
    int early = atomic_load(&ctx_destroyed_during_load);
    pthread_mutex_lock(&lib_load_gate);
    lib_load_hold = 0;
    pthread_cond_broadcast(&lib_load_cond);
    pthread_mutex_unlock(&lib_load_gate);
    void *lib = NULL;
    REQUIRE(pthread_join(loader, &lib) == 0 && lib != NULL);
    REQUIRE(pthread_join(destroyer, NULL) == 0);
    REQUIRE(atomic_load(&ctx_destroyed_during_load) == 1);
    nvml_lag_ctx_free = 0;
    fake_nvml_used -= nvml_lagged_free;
    nvml_lagged_free = 0;
    LOG_WARN("l31: charge=%zu MiB real=%zu MiB destroyed_during_load=%d",
             (size_t)(library_charge() / MIB), (size_t)(fake_nvml_used / MIB), early);
    REQUIRE(library_charge() == fake_nvml_used);
    REQUIRE(library_charge() == 768 * MIB);
    /* What the limit leaves is what the GPU really has free. */
    REQUIRE(reserve_device_memory(TEST_DEV, 1664 * MIB) == CUDA_SUCCESS);
    REQUIRE(early == 0);
    REQUIRE(cuCtxDestroy_v2(b) == CUDA_SUCCESS);
    REQUIRE(cuCtxDestroy_v2(c) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 256 * MIB);
    current_ctx = a;
    REQUIRE(cuLibraryUnload((CUlibrary)lib) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    return 0;
}

/* L32: with eager loading, loads and context churn take turns: two threads
 * creating and destroying contexts nonstop do not starve a thread loading
 * libraries. */
static _Atomic int churn_stop;
static _Atomic int churn_loads, churn_pairs;
static void *churn_loader(void *arg) {
    while (!atomic_load(&churn_stop)) {
        CUlibrary lib = NULL;
        if (cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) != CUDA_SUCCESS ||
            cuLibraryUnload(lib) != CUDA_SUCCESS) {
            return NULL;
        }
        atomic_fetch_add(&churn_loads, 1);
    }
    return arg;
}

static void *churn_contexts(void *arg) {
    (void)arg;
    while (!atomic_load(&churn_stop)) {
        CUcontext c = NULL;
        if (cuCtxCreate_v2(&c, 0, TEST_DEV) != CUDA_SUCCESS || cuCtxDestroy_v2(c) != CUDA_SUCCESS) {
            return NULL;
        }
        atomic_fetch_add(&churn_pairs, 1);
    }
    return (void *)1;
}

static int test_l32_loads_not_starved_by_context_churn(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 4096 * MIB) == 0);
    reset_fake_libraries();
    primary_refcount = 0;
    fake_loading_mode = CU_MODULE_EAGER_LOADING;
    lib_load_size = 1 * MIB;
    CUcontext a = NULL;
    REQUIRE(cuCtxCreate_v2(&a, 0, TEST_DEV) == CUDA_SUCCESS);
    ctx_op_delay_us = 200;
    ctx_create_keeps_current = 1;
    current_ctx = a;
    atomic_store(&churn_stop, 0);
    atomic_store(&churn_loads, 0);
    atomic_store(&churn_pairs, 0);
    pthread_t l, c1, c2;
    REQUIRE(pthread_create(&c1, NULL, churn_contexts, NULL) == 0);
    REQUIRE(pthread_create(&c2, NULL, churn_contexts, NULL) == 0);
    REQUIRE(pthread_create(&l, NULL, churn_loader, a) == 0);
    usleep(500000);
    atomic_store(&churn_stop, 1);
    void *rl = NULL, *r1 = NULL, *r2 = NULL;
    REQUIRE(pthread_join(l, &rl) == 0 && pthread_join(c1, &r1) == 0 && pthread_join(c2, &r2) == 0);
    REQUIRE(rl != NULL && r1 != NULL && r2 != NULL);
    ctx_op_delay_us = 0;
    ctx_create_keeps_current = 0;
    int loads = atomic_load(&churn_loads), pairs = atomic_load(&churn_pairs);
    LOG_WARN("l32: %d loads, %d context pairs", loads, pairs);
    /* Each load waits for at most the two churn threads' turns, so loads keep
     * pace with a sizeable fraction of the pairs. */
    REQUIRE(loads * 4 >= pairs);
    current_ctx = a;
    REQUIRE(library_charge() == 0);
    REQUIRE(fake_nvml_used == 0);
    return 0;
}

/* L33: an eager library load stays exact when another thread's stream sync
 * releases retained pool memory between its pre-load and post-load samples. */
static void *stream_sync_paused_worker(void *arg) {
    (void)arg;
    return (void *)(uintptr_t)(cuStreamSynchronize((CUstream)(uintptr_t)0x1) != CUDA_SUCCESS);
}

static int test_l33_eager_load_pool_release_during_load(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 1024 * MIB) == 0);
    reset_fake_libraries();
    primary_refcount = 0;
    fake_loading_mode = CU_MODULE_EAGER_LOADING;
    CUcontext a = NULL;
    REQUIRE(cuCtxCreate_v2(&a, 0, TEST_DEV) == CUDA_SUCCESS);

    CUstream s = (CUstream)(uintptr_t)0x2;
    CUdeviceptr ptr = 0;
    REQUIRE(allocate_async_raw(&ptr, 32 * MIB, s) == CUDA_SUCCESS);
    REQUIRE(free_raw_async(ptr, s) == CUDA_SUCCESS);
    sync_releases_pool = 1;
    lib_load_size = 128 * MIB;
    lib_load_wait_after_place = 1;
    pthread_mutex_lock(&lib_load_gate);
    lib_load_hold = 1;
    pthread_mutex_unlock(&lib_load_gate);
    pthread_mutex_lock(&inflight_gate);
    stream_sync_hold = 1;
    stream_sync_entered = 0;
    pthread_mutex_unlock(&inflight_gate);

    pthread_t loader, syncer;
    REQUIRE(pthread_create(&loader, NULL, eager_load_thread, a) == 0);
    pthread_mutex_lock(&lib_load_gate);
    while (!lib_load_inside) {
        pthread_cond_wait(&lib_load_cond, &lib_load_gate);
    }
    pthread_mutex_unlock(&lib_load_gate);
    REQUIRE(pthread_create(&syncer, NULL, stream_sync_paused_worker, NULL) == 0);
    pthread_mutex_lock(&inflight_gate);
    while (!stream_sync_entered) {
        pthread_cond_wait(&inflight_cond, &inflight_gate);
    }
    pthread_mutex_unlock(&inflight_gate);

    pthread_mutex_lock(&lib_load_gate);
    lib_load_hold = 0;
    pthread_cond_broadcast(&lib_load_cond);
    pthread_mutex_unlock(&lib_load_gate);
    void *lib = NULL;
    REQUIRE(pthread_join(loader, &lib) == 0 && lib != NULL);
    /* The pool backing left the driver's NVML count while its charge is still
     * on the books; the load is charged without that difference. */
    REQUIRE(library_charge() == 128 * MIB);

    pthread_mutex_lock(&inflight_gate);
    stream_sync_hold = 0;
    pthread_cond_broadcast(&inflight_cond);
    pthread_mutex_unlock(&inflight_gate);
    void *sync_ret = NULL;
    REQUIRE(pthread_join(syncer, &sync_ret) == 0 && sync_ret == NULL);
    REQUIRE(library_charge() == 128 * MIB);
    REQUIRE(cuLibraryUnload((CUlibrary)lib) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);
    REQUIRE(fake_nvml_used == 0);
    return 0;
}

/* L34: when the pre-load pool snapshots fail, the load stays on raw samples
 * at both ends, so a pool backing release already made before the load is
 * not charged to it. The stream sync has given the 32 MiB backing back while
 * its charge is still on the books until the sync returns (held here). */
static int test_l34_eager_load_raw_baseline_after_pool_release(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 1024 * MIB) == 0);
    reset_fake_libraries();
    primary_refcount = 0;
    fake_loading_mode = CU_MODULE_EAGER_LOADING;
    CUcontext a = NULL;
    REQUIRE(cuCtxCreate_v2(&a, 0, TEST_DEV) == CUDA_SUCCESS);

    CUstream s = (CUstream)(uintptr_t)0x2;
    CUdeviceptr ptr = 0;
    REQUIRE(allocate_async_raw(&ptr, 32 * MIB, s) == CUDA_SUCCESS);
    REQUIRE(free_raw_async(ptr, s) == CUDA_SUCCESS);
    sync_releases_pool = 1;
    lib_load_size = 128 * MIB;
    pthread_mutex_lock(&inflight_gate);
    stream_sync_hold = 1;
    stream_sync_entered = 0;
    pthread_mutex_unlock(&inflight_gate);
    pthread_t syncer;
    REQUIRE(pthread_create(&syncer, NULL, stream_sync_paused_worker, NULL) == 0);
    pthread_mutex_lock(&inflight_gate);
    while (!stream_sync_entered) {
        pthread_cond_wait(&inflight_cond, &inflight_gate);
    }
    pthread_mutex_unlock(&inflight_gate);

    /* The pre-load pool snapshots fail; the post-load one succeeds. */
    fail_pool_snapshot_until_load = 1;
    CUlibrary lib = NULL;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(lib != NULL);
    LOG_WARN("l34: charge=%zu MiB", (size_t)(library_charge() / MIB));
    REQUIRE(library_charge() == 128 * MIB);

    pthread_mutex_lock(&inflight_gate);
    stream_sync_hold = 0;
    pthread_cond_broadcast(&inflight_cond);
    pthread_mutex_unlock(&inflight_gate);
    void *sync_ret = NULL;
    REQUIRE(pthread_join(syncer, &sync_ret) == 0 && sync_ret == NULL);
    REQUIRE(library_charge() == 128 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 128 * MIB);
    REQUIRE(fake_nvml_used == 128 * MIB);
    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);
    REQUIRE(fake_nvml_used == 0);
    return 0;
}

/* L35/L36/L37/L39/L40: an eager load of 128 MiB whose post-load sample fails
 * while a stream sync has released the pool's 32 MiB backing is resolved by
 * the next module load, with the sync's refund before or after that
 * resolution. Either way the library is charged only the 128 MiB it placed.
 * raw_resolver: 1 falls back to a raw baseline (the resolver then re-reads
 * pool snapshots to obtain its pool-adjusted resolution sample), 2 keeps pool
 * snapshots unavailable so the pool-adjusted record stays pending until a
 * later sample can resolve it. */
static int eager_pending_pool_refund_case(int refund_before_resolve, int raw_resolver) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 1024 * MIB) == 0);
    reset_fake_libraries();
    primary_refcount = 0;
    fake_loading_mode = CU_MODULE_EAGER_LOADING;
    CUcontext a = NULL;
    REQUIRE(cuCtxCreate_v2(&a, 0, TEST_DEV) == CUDA_SUCCESS);

    CUstream s = (CUstream)(uintptr_t)0x2;
    CUdeviceptr ptr = 0;
    REQUIRE(allocate_async_raw(&ptr, 32 * MIB, s) == CUDA_SUCCESS);
    REQUIRE(free_raw_async(ptr, s) == CUDA_SUCCESS);
    sync_releases_pool = 1;
    lib_load_size = 128 * MIB;
    lib_load_wait_after_place = 1;
    fail_sample_after_lib_load = 1;
    pthread_mutex_lock(&lib_load_gate);
    lib_load_hold = 1;
    lib_load_inside = 0;
    pthread_mutex_unlock(&lib_load_gate);
    pthread_mutex_lock(&inflight_gate);
    stream_sync_hold = 1;
    stream_sync_entered = 0;
    pthread_mutex_unlock(&inflight_gate);

    pthread_t loader, syncer;
    REQUIRE(pthread_create(&loader, NULL, eager_load_thread, a) == 0);
    pthread_mutex_lock(&lib_load_gate);
    while (!lib_load_inside) {
        pthread_cond_wait(&lib_load_cond, &lib_load_gate);
    }
    pthread_mutex_unlock(&lib_load_gate);
    REQUIRE(pthread_create(&syncer, NULL, stream_sync_paused_worker, NULL) == 0);
    pthread_mutex_lock(&inflight_gate);
    while (!stream_sync_entered) {
        pthread_cond_wait(&inflight_cond, &inflight_gate);
    }
    pthread_mutex_unlock(&inflight_gate);

    pthread_mutex_lock(&lib_load_gate);
    lib_load_hold = 0;
    pthread_cond_broadcast(&lib_load_cond);
    pthread_mutex_unlock(&lib_load_gate);
    void *lib = NULL;
    REQUIRE(pthread_join(loader, &lib) == 0 && lib != NULL);
    /* The post-load sample failed, so the load is pending on its baseline. */
    REQUIRE(library_charge() == 0);

    if (refund_before_resolve) {
        pthread_mutex_lock(&inflight_gate);
        stream_sync_hold = 0;
        pthread_cond_broadcast(&inflight_cond);
        pthread_mutex_unlock(&inflight_gate);
        void *sync_ret = NULL;
        REQUIRE(pthread_join(syncer, &sync_ret) == 0 && sync_ret == NULL);
    }
    CUmodule mod = NULL;
    next_module_size = 32 * MIB;
    if (raw_resolver == 1) {
        fail_pool_snapshot_reads = 3;
    } else if (raw_resolver == 2) {
        fail_pool_snapshot_until_load = 1;
    }
    REQUIRE(cuModuleLoad(&mod, "next.cubin") == CUDA_SUCCESS && mod != NULL);
    fail_pool_snapshot_reads = 0;
    fail_pool_snapshot_until_load = 0;
    if (raw_resolver == 2) {
        /* No pool-adjusted sample for this resolution: the library stays
         * pending instead of being charged from a stale pool offset. */
        REQUIRE(library_charge() == 32 * MIB);
        REQUIRE(cuCtxSetLimit(CU_LIMIT_PRINTF_FIFO_SIZE, 64 * 1024) == CUDA_SUCCESS);
    }
    /* The library is charged the 128 MiB it placed and the module 32 MiB. */
    LOG_WARN("l3%c: charge=%zu MiB",
             raw_resolver == 2 ? '0'
               : raw_resolver ? (refund_before_resolve ? '9' : '7')
                              : (refund_before_resolve ? '5' : '6'),
             (size_t)(library_charge() / MIB));
    REQUIRE(library_charge() == (128 + 32) * MIB);
    if (!refund_before_resolve) {
        pthread_mutex_lock(&inflight_gate);
        stream_sync_hold = 0;
        pthread_cond_broadcast(&inflight_cond);
        pthread_mutex_unlock(&inflight_gate);
        void *sync_ret = NULL;
        REQUIRE(pthread_join(syncer, &sync_ret) == 0 && sync_ret == NULL);
    }
    REQUIRE(library_charge() == (128 + 32) * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == (128 + 32) * MIB);
    REQUIRE(fake_nvml_used == (128 + 32) * MIB);
    REQUIRE(cuModuleUnload(mod) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 128 * MIB);
    current_ctx = a;
    REQUIRE(cuLibraryUnload((CUlibrary)lib) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);
    REQUIRE(fake_nvml_used == 0);
    return 0;
}

static int test_l35_eager_pending_pool_refund_before_resolve(void) {
    return eager_pending_pool_refund_case(1, 0);
}

static int test_l36_eager_pending_pool_refund_after_resolve(void) {
    return eager_pending_pool_refund_case(0, 0);
}

static int test_l37_eager_pending_raw_resolver(void) {
    return eager_pending_pool_refund_case(0, 1);
}

static int test_l39_eager_pending_raw_resolver_after_refund(void) {
    return eager_pending_pool_refund_case(1, 1);
}

static int test_l40_pooled_pending_defers_without_pool_snapshot(void) {
    return eager_pending_pool_refund_case(1, 2);
}

typedef struct {
    CUmodule *mod;
    CUresult res;
} module_load_job_t;

static void *pending_module_load_worker(void *arg) {
    module_load_job_t *job = arg;
    job->res = cuModuleLoadData(job->mod, "pending.ptx");
    return NULL;
}

/* L38/L41: a module load's post-load sample fails while another thread's
 * stream sync has released the pool's 32 MiB backing (its charge still on the
 * books), so the pending baseline is pool-adjusted. The next cuCtxSetLimit
 * samples raw; it must still charge the module the 128 MiB it placed, also
 * when the sync's refund lands before the resolution. */
static int module_pending_raw_limit_resolver_case(int refund_before_resolve) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 1024 * MIB) == 0);
    reset_fake_libraries();
    primary_refcount = 0;
    CUcontext a = NULL;
    REQUIRE(cuCtxCreate_v2(&a, 0, TEST_DEV) == CUDA_SUCCESS);

    CUstream s = (CUstream)(uintptr_t)0x2;
    CUdeviceptr ptr = 0;
    REQUIRE(allocate_async_raw(&ptr, 32 * MIB, s) == CUDA_SUCCESS);
    REQUIRE(free_raw_async(ptr, s) == CUDA_SUCCESS);
    sync_releases_pool = 1;
    next_module_size = 128 * MIB;
    pthread_mutex_lock(&inflight_gate);
    post_load_hold_mem_op = 1;
    post_load_mem_op_ready = 0;
    post_load_mem_op_held = 0;
    post_load_mem_op_release = 0;
    pthread_mutex_unlock(&inflight_gate);

    CUmodule mod = NULL;
    module_load_job_t job = {&mod, CUDA_ERROR_UNKNOWN};
    pthread_t loader, syncer;
    REQUIRE(pthread_create(&loader, NULL, pending_module_load_worker, &job) == 0);
    pthread_mutex_lock(&inflight_gate);
    while (!post_load_mem_op_ready) {
        pthread_cond_wait(&inflight_cond, &inflight_gate);
    }
    pthread_mutex_unlock(&inflight_gate);

    pthread_mutex_lock(&inflight_gate);
    stream_sync_hold = 1;
    stream_sync_entered = 0;
    pthread_mutex_unlock(&inflight_gate);
    REQUIRE(pthread_create(&syncer, NULL, stream_sync_paused_worker, NULL) == 0);
    pthread_mutex_lock(&inflight_gate);
    while (!stream_sync_entered) {
        pthread_cond_wait(&inflight_cond, &inflight_gate);
    }
    pthread_mutex_unlock(&inflight_gate);

    /* The post-load sample fails while the pool-adjusted baseline is kept. */
    fail_next_nvml_sample = 1;
    pthread_mutex_lock(&inflight_gate);
    post_load_mem_op_held = 1;
    pthread_cond_broadcast(&inflight_cond);
    pthread_mutex_unlock(&inflight_gate);
    REQUIRE(pthread_join(loader, NULL) == 0);
    REQUIRE(job.res == CUDA_SUCCESS && mod != NULL);
    /* The module is resident and pending on its pool-adjusted baseline. */
    REQUIRE(current_module_size() == 0);

    if (refund_before_resolve) {
        pthread_mutex_lock(&inflight_gate);
        stream_sync_hold = 0;
        pthread_cond_broadcast(&inflight_cond);
        pthread_mutex_unlock(&inflight_gate);
        void *sync_ret = NULL;
        REQUIRE(pthread_join(syncer, &sync_ret) == 0 && sync_ret == NULL);
    }
    /* cuCtxSetLimit samples raw; resolving takes a pool-adjusted sample. */
    REQUIRE(cuCtxSetLimit(CU_LIMIT_PRINTF_FIFO_SIZE, 64 * 1024) == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 128 * MIB);

    if (!refund_before_resolve) {
        pthread_mutex_lock(&inflight_gate);
        stream_sync_hold = 0;
        pthread_cond_broadcast(&inflight_cond);
        pthread_mutex_unlock(&inflight_gate);
        void *sync_ret = NULL;
        REQUIRE(pthread_join(syncer, &sync_ret) == 0 && sync_ret == NULL);
    }
    REQUIRE(current_module_size() == 128 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 128 * MIB);
    REQUIRE(fake_nvml_used == 128 * MIB);
    post_load_hold_mem_op = 0;
    REQUIRE(cuModuleUnload(mod) == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 0);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);
    REQUIRE(fake_nvml_used == 0);
    return 0;
}

static int test_l38_module_pending_raw_limit_resolver(void) {
    return module_pending_raw_limit_resolver_case(0);
}

static int test_l41_module_pending_raw_limit_resolver_after_refund(void) {
    return module_pending_raw_limit_resolver_case(1);
}

/* L11: a load with no current context (a runtime loading before its context
 * exists) has nothing to sample and charges nothing here.  It must not start
 * HAMi either: host PID detection sizes the context, and the library the
 * context creation places has to be in that size. */
static int test_l11_load_without_context(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    reset_fake_libraries();
    current_ctx = NULL;
    CUlibrary lib = NULL;
    int hostpid_calls = ensure_hostpid_calls;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryLoadFromFile(&lib, "k.cubin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(ensure_hostpid_calls == hostpid_calls);
    REQUIRE(nvml_sample_calls == 0);
    REQUIRE(library_charge() == 0);
    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    return 0;
}
#endif

/* Raising the stack limit is charged to the context as context memory,
 * lowering it refunds, a change over quota is undone, a change that cannot be
 * measured never fails the call, is not charged and keeps earlier charges, and
 * destroying the context refunds the rest. The quota is 512 MiB. */
/* The malloc heap is backed at the first launch of a kernel that calls
 * malloc, so nothing can be sampled when it is set: a raise is charged at the
 * size asked for (also when the samples fail), refused past the quota with
 * the old size put back, and refunded when lowered before first use. */
static int test_ctx_set_limit_malloc_heap(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    current_ctx = (CUcontext)(uintptr_t)0x380;
    fake_heap_limit = 8 * MIB;
    fake_heap_used = 0;
    uint64_t base = get_gpu_memory_usage(TEST_DEV);
    uint64_t base_ctx = current_context_size();
    uint64_t nvml_before = fake_nvml_used;

    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 72 * MIB) == CUDA_SUCCESS);
    REQUIRE(fake_nvml_used == nvml_before);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 64 * MIB);
    REQUIRE(current_context_size() == base_ctx + 64 * MIB);

    uint64_t refusals = limit_refusals(TEST_DEV);
    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 1024 * MIB) == CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(fake_heap_limit == 72 * MIB);
    REQUIRE(limit_refusals(TEST_DEV) == refusals + 1);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 64 * MIB);

    nvml_samples = 0;
    nvml_fail_sample = 1;
    nvml_fail_count = 100;
    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 136 * MIB) == CUDA_SUCCESS);
    nvml_fail_count = 0;
    nvml_fail_sample = 0;
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 128 * MIB);

    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 8 * MIB) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base);
    REQUIRE(current_context_size() == base_ctx);

    /* Once a kernel has used it the driver refuses a change: nothing moves. */
    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 72 * MIB) == CUDA_SUCCESS);
    fake_heap_used = 1;
    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 200 * MIB) == CUDA_ERROR_INVALID_VALUE);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 64 * MIB);
    fake_heap_used = 0;
    return 0;
}

/* The driver keeps the modules and the malloc heap of a green context until the
 * primary context is torn down, so destroying the green context keeps their
 * charges, and the last primary release refunds them. */
static int test_green_context_keeps_its_charges(void) {
    CUcontext primary = NULL;
    CUcontext green = (CUcontext)(uintptr_t)0x3a0;
    cuuint64_t green_id = (cuuint64_t)(uintptr_t)green;
    CUmodule module = NULL, unloaded = NULL;

    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    REQUIRE(cuDevicePrimaryCtxRetain(&primary, TEST_DEV) == CUDA_SUCCESS);
    REQUIRE(chunk_green_context(green, green_id, TEST_DEV) == 0);
    uint64_t base = get_gpu_memory_usage(TEST_DEV);

    current_ctx = green;
    next_module_size = 64 * MIB;
    REQUIRE(cuModuleLoadData(&module, "ptx") == CUDA_SUCCESS);
    REQUIRE(cuModuleLoadData(&unloaded, "ptx") == CUDA_SUCCESS);
    fake_heap_limit = 8 * MIB;
    fake_heap_used = 0;
    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 72 * MIB) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 192 * MIB);

    module_context_destroyed(green, green_id);
    chunk_green_context_destroyed(green, green_id);
    current_ctx = primary;
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 192 * MIB);

    REQUIRE(cuModuleUnload(unloaded) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 128 * MIB);
    /* The primary context has the same heap, so it can lower it. */
    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 40 * MIB) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 96 * MIB);
    REQUIRE(cuDevicePrimaryCtxRelease_v2(TEST_DEV) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base);
    return 0;
}

/* A first use in a green context whose sample failed waits for the next
 * sample on the device. Destroying the green context does not drop it: the
 * driver keeps what the use placed until the primary context goes away, so
 * the next launch in the primary context charges it once. */
static int test_green_context_keeps_pending_first_use(void) {
    CUcontext primary = NULL;
    CUcontext green = (CUcontext)(uintptr_t)0x3b0;
    cuuint64_t green_id = (cuuint64_t)(uintptr_t)green;
    CUlibrary lib = NULL;
    CUkernel k = NULL;

    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    reset_fake_libraries();
    REQUIRE(cuDevicePrimaryCtxRetain(&primary, TEST_DEV) == CUDA_SUCCESS);
    REQUIRE(chunk_green_context(green, green_id, TEST_DEV) == 0);
    current_ctx = green;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryGetKernel(&k, lib, "touch") == CUDA_SUCCESS);
    lib_first_use_size = 96 * MIB;
    fail_sample_after_launch = 1;
    REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);

    module_context_destroyed(green, green_id);
    chunk_green_context_destroyed(green, green_id);
    current_ctx = primary;
    /* The code is already there: the primary context shares it. */
    lib_first_use_size = 0;
    REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 96 * MIB);
    int samples = nvml_sample_calls;
    REQUIRE(cuLaunchKernel((CUfunction)k, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(nvml_sample_calls == samples);
    REQUIRE(library_charge() == 96 * MIB);
    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 0);
    REQUIRE(cuDevicePrimaryCtxRelease_v2(TEST_DEV) == CUDA_SUCCESS);
    return 0;
}

/* When the launch that backs the heap is sampled as a library kernel's first
 * use, the heap charged when it was set is not charged again, also when the
 * sample fails and is resolved later, while a first use that does not back
 * it is charged in full, however large. A raise whose new limit cannot be
 * read is charged as asked and a decrease keeps its charge, and the next
 * change is measured from the limit charged for, so nothing is charged or
 * refunded twice, also when the driver rounds the limit; a heap whose old
 * limit cannot be read is left unchanged; a decrease refunds at most what
 * the heap was charged, never another limit's charge. */
static int test_ctx_set_limit_malloc_heap_first_launch(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    reset_fake_libraries();
    current_ctx = (CUcontext)(uintptr_t)0x390;
    fake_heap_limit = 8 * MIB;
    fake_heap_used = 0;
    uint64_t base = get_gpu_memory_usage(TEST_DEV);
    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 72 * MIB) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 64 * MIB);

    CUlibrary l1 = NULL, l2 = NULL;
    CUkernel k1 = NULL, k2 = NULL;
    REQUIRE(cuLibraryLoadData(&l1, "a", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryLoadData(&l2, "b", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryGetKernel(&k1, l1, "touch") == CUDA_SUCCESS);
    REQUIRE(cuLibraryGetKernel(&k2, l2, "touch") == CUDA_SUCCESS);
    /* As large as the heap raise, but it does not call malloc. */
    lib_first_use_size = 64 * MIB;
    REQUIRE(cuLaunchKernel((CUfunction)k1, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 64 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 128 * MIB);

    /* 72 MiB of heap appear: the 64 MiB raise was charged at set, so this use
     * is charged its 4 MiB and the 8 MiB default heap. */
    lib_first_use_size = 4 * MIB;
    fake_launch_backs_heap = 1;
    REQUIRE(cuLaunchKernel((CUfunction)k2, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(fake_heap_used);
    REQUIRE(library_charge() == 76 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 140 * MIB);
    REQUIRE(cuLibraryUnload(l1) == CUDA_SUCCESS);
    REQUIRE(cuLibraryUnload(l2) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 64 * MIB);
    fake_nvml_used -= fake_heap_limit;
    fake_heap_used = 0;

    /* The sample after the launch that backs the heap fails: the next one
     * charges the use from its baseline, still without the heap. */
    current_ctx = (CUcontext)(uintptr_t)0x392;
    fake_heap_limit = 8 * MIB;
    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 72 * MIB) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 128 * MIB);
    CUlibrary l3 = NULL;
    CUkernel k3 = NULL;
    REQUIRE(cuLibraryLoadData(&l3, "c", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryGetKernel(&k3, l3, "touch") == CUDA_SUCCESS);
    fake_launch_backs_heap = 1;
    fail_sample_after_launch = 1;
    REQUIRE(cuLaunchKernel((CUfunction)k3, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(fake_heap_used);
    REQUIRE(library_charge() == 0);
    REQUIRE(cuLaunchKernel((CUfunction)k3, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 12 * MIB);
    REQUIRE(cuLibraryUnload(l3) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 128 * MIB);
    fake_nvml_used -= fake_heap_limit;
    fake_heap_used = 0;

    current_ctx = (CUcontext)(uintptr_t)0x391;
    fake_heap_limit = 8 * MIB;
    fake_heap_get_fails_after_set = 1;
    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 40 * MIB) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 160 * MIB);
    fake_heap_get_fails_after_set = 1;
    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 8 * MIB) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 160 * MIB);
    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 40 * MIB) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 160 * MIB);
    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 8 * MIB) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 128 * MIB);
    fake_heap_get_fails = 1;
    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 72 * MIB) == CUDA_ERROR_UNKNOWN);
    REQUIRE(fake_heap_limit == 8 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 128 * MIB);

    /* The driver rounds the heap up, and the new limit of a decrease cannot
     * be read: the charge is kept, and the next change settles it exactly. */
    current_ctx = (CUcontext)(uintptr_t)0x394;
    fake_heap_limit = 8 * MIB;
    fake_heap_round = 4096;
    uint64_t before_round = get_gpu_memory_usage(TEST_DEV);
    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 40 * MIB + 1) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == before_round + 32 * MIB + 4096);
    fake_heap_get_fails_after_set = 1;
    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 8 * MIB + 1) == CUDA_SUCCESS);
    REQUIRE(fake_heap_limit == 8 * MIB + 4096);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == before_round + 32 * MIB + 4096);
    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 24 * MIB) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == before_round + 16 * MIB);
    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 8 * MIB) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == before_round);
    fake_heap_round = 0;

    /* A decrease whose new limit cannot be read keeps its charge, and the
     * first use that backs the heap is sampled only after the limit is read
     * and that charge settled: 8 MiB of heap and 4 MiB of code. */
    current_ctx = (CUcontext)(uintptr_t)0x395;
    fake_heap_limit = 8 * MIB;
    uint64_t before_settle = get_gpu_memory_usage(TEST_DEV);
    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 72 * MIB) == CUDA_SUCCESS);
    fake_heap_get_fails_after_set = 1;
    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 8 * MIB) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == before_settle + 64 * MIB);
    CUlibrary l5 = NULL;
    CUkernel k5 = NULL;
    REQUIRE(cuLibraryLoadData(&l5, "e", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryGetKernel(&k5, l5, "touch") == CUDA_SUCCESS);
    lib_first_use_size = 4 * MIB;
    fake_launch_backs_heap = 1;
    REQUIRE(cuLaunchKernel((CUfunction)k5, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(fake_heap_used);
    REQUIRE(library_charge() == 12 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == before_settle + 12 * MIB);
    REQUIRE(cuLibraryUnload(l5) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == before_settle);
    fake_nvml_used -= fake_heap_limit;
    fake_heap_used = 0;

    /* Whether the first use backed the heap cannot be read after it. A later
     * read that finds the heap backed cannot tell which launch backed it, so
     * the use keeps its full charge and the raise keeps its own, also after
     * the library is unloaded: 64 MiB on the context, 76 and 2 MiB of code. */
    current_ctx = (CUcontext)(uintptr_t)0x396;
    fake_heap_limit = 8 * MIB;
    uint64_t before_unknown = get_gpu_memory_usage(TEST_DEV);
    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 72 * MIB) == CUDA_SUCCESS);
    CUlibrary l6 = NULL, l7 = NULL;
    CUkernel k6 = NULL, k7 = NULL;
    REQUIRE(cuLibraryLoadData(&l6, "f", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryLoadData(&l7, "g", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryGetKernel(&k6, l6, "touch") == CUDA_SUCCESS);
    REQUIRE(cuLibraryGetKernel(&k7, l7, "touch") == CUDA_SUCCESS);
    lib_first_use_size = 4 * MIB;
    fake_launch_backs_heap = 1;
    fake_heap_get_fails_after_launch = 1;
    REQUIRE(cuLaunchKernel((CUfunction)k6, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(fake_heap_used);
    REQUIRE(library_charge() == 76 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == before_unknown + 140 * MIB);
    lib_first_use_size = 2 * MIB;
    REQUIRE(cuLaunchKernel((CUfunction)k7, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 78 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == before_unknown + 142 * MIB);
    REQUIRE(cuLibraryUnload(l6) == CUDA_SUCCESS);
    REQUIRE(cuLibraryUnload(l7) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == before_unknown + 64 * MIB);
    fake_nvml_used -= fake_heap_limit;
    fake_heap_used = 0;

    /* The read before the first use fails. This launch may back the heap or
     * it may be backed already, so nothing is taken out of its sample: when
     * this launch backs it, the use is charged the heap as well (76 MiB),
     * and when it was backed before, the use is charged only its code. */
    current_ctx = (CUcontext)(uintptr_t)0x398;
    fake_heap_limit = 8 * MIB;
    uint64_t before_probe = get_gpu_memory_usage(TEST_DEV);
    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 72 * MIB) == CUDA_SUCCESS);
    CUlibrary l10 = NULL;
    CUkernel k10 = NULL;
    REQUIRE(cuLibraryLoadData(&l10, "j", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryGetKernel(&k10, l10, "touch") == CUDA_SUCCESS);
    lib_first_use_size = 4 * MIB;
    fake_launch_backs_heap = 1;
    fake_heap_get_fails = 1;
    REQUIRE(cuLaunchKernel((CUfunction)k10, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(fake_heap_used);
    REQUIRE(library_charge() == 76 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == before_probe + 140 * MIB);
    REQUIRE(cuLibraryUnload(l10) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == before_probe + 64 * MIB);
    fake_nvml_used -= fake_heap_limit;
    fake_heap_used = 0;

    current_ctx = (CUcontext)(uintptr_t)0x399;
    fake_heap_limit = 8 * MIB;
    uint64_t before_backed = get_gpu_memory_usage(TEST_DEV);
    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 72 * MIB) == CUDA_SUCCESS);
    /* An untracked launch backs the heap outside any sample. */
    fake_nvml_used += fake_heap_limit;
    fake_heap_used = 1;
    CUlibrary l11 = NULL;
    CUkernel k11 = NULL;
    REQUIRE(cuLibraryLoadData(&l11, "k", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryGetKernel(&k11, l11, "touch") == CUDA_SUCCESS);
    lib_first_use_size = 4 * MIB;
    fake_heap_get_fails = 1;
    REQUIRE(cuLaunchKernel((CUfunction)k11, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 4 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == before_backed + 68 * MIB);
    REQUIRE(cuLibraryUnload(l11) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == before_backed + 64 * MIB);
    fake_nvml_used -= fake_heap_limit;
    fake_heap_used = 0;

    /* The same, but the next read finds the heap not backed: the first use
     * did not back it and nothing is refunded, and the use that backs it
     * later leaves the raise out of its sample as usual. */
    current_ctx = (CUcontext)(uintptr_t)0x397;
    fake_heap_limit = 8 * MIB;
    uint64_t before_unbacked = get_gpu_memory_usage(TEST_DEV);
    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 72 * MIB) == CUDA_SUCCESS);
    CUlibrary l8 = NULL, l9 = NULL;
    CUkernel k8 = NULL, k9 = NULL;
    REQUIRE(cuLibraryLoadData(&l8, "h", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryLoadData(&l9, "i", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryGetKernel(&k8, l8, "touch") == CUDA_SUCCESS);
    REQUIRE(cuLibraryGetKernel(&k9, l9, "touch") == CUDA_SUCCESS);
    lib_first_use_size = 4 * MIB;
    fake_heap_get_fails_after_launch = 1;
    REQUIRE(cuLaunchKernel((CUfunction)k8, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(!fake_heap_used);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == before_unbacked + 68 * MIB);
    lib_first_use_size = 2 * MIB;
    fake_launch_backs_heap = 1;
    REQUIRE(cuLaunchKernel((CUfunction)k9, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(fake_heap_used);
    REQUIRE(library_charge() == 14 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == before_unbacked + 78 * MIB);
    REQUIRE(cuLibraryUnload(l8) == CUDA_SUCCESS);
    REQUIRE(cuLibraryUnload(l9) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == before_unbacked + 64 * MIB);
    fake_nvml_used -= fake_heap_limit;
    fake_heap_used = 0;

    /* The stack starts 32 MiB above what it was charged for, as the driver
     * grew it on its own, so lowering it frees more than it was charged:
     * the decrease refunds at most what the stack was charged (16 MiB),
     * never what the heap holds (64 MiB). */
    current_ctx = (CUcontext)(uintptr_t)0x39a;
    fake_heap_limit = 8 * MIB;
    size_t stack_before = fake_stack_limit;
    fake_stack_limit = stack_before + 32 * 1024;
    fake_nvml_used += 32 * MIB;
    uint64_t before_stack_heap = get_gpu_memory_usage(TEST_DEV);
    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 72 * MIB) == CUDA_SUCCESS);
    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, stack_before + 48 * 1024) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == before_stack_heap + 80 * MIB);
    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, stack_before + 1024) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == before_stack_heap + 64 * MIB);
    /* The heap still refunds its own charge. */
    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 8 * MIB) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == before_stack_heap);
    fake_nvml_used -= (fake_stack_limit - stack_before) * 1024;
    fake_stack_limit = stack_before;

    /* Lowering a heap that was never charged refunds nothing, though the
     * context was charged for its stack. */
    current_ctx = (CUcontext)(uintptr_t)0x393;
    fake_heap_limit = 8 * MIB;
    uint64_t before_stack = get_gpu_memory_usage(TEST_DEV);
    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, fake_stack_limit + 16 * 1024) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == before_stack + 16 * MIB);
    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 0) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == before_stack + 16 * MIB);

    /* Another launch backs the heap right after this use is sampled: the
     * heap is not in the sample, so the use keeps the 4 MiB its code
     * placed and the heap keeps its own charge. */
    current_ctx = (CUcontext)(uintptr_t)0x3a0;
    fake_heap_limit = 8 * MIB;
    uint64_t before_other = get_gpu_memory_usage(TEST_DEV);
    REQUIRE(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 72 * MIB) == CUDA_SUCCESS);
    CUlibrary l12 = NULL;
    CUkernel k12 = NULL;
    REQUIRE(cuLibraryLoadData(&l12, "l", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryGetKernel(&k12, l12, "touch") == CUDA_SUCCESS);
    lib_first_use_size = 4 * MIB;
    other_backs_heap_after_launch = 1;
    REQUIRE(cuLaunchKernel((CUfunction)k12, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(fake_heap_used);
    REQUIRE(library_charge() == 4 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == before_other + 68 * MIB);
    REQUIRE(cuLibraryUnload(l12) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == before_other + 64 * MIB);
    fake_nvml_used -= fake_heap_limit;
    fake_heap_used = 0;
    return 0;
}

static int test_ctx_set_limit_charge(void) {
    CUcontext ctx = (CUcontext)(uintptr_t)0x300;
    current_ctx = ctx;
    uint64_t base = get_gpu_memory_usage(TEST_DEV);
    uint64_t base_ctx = current_context_size();

    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 64 * 1024) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 64 * MIB);
    REQUIRE(current_context_size() == base_ctx + 64 * MIB);
    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 128 * 1024) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 128 * MIB);

    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 32 * 1024) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 32 * MIB);
    REQUIRE(current_context_size() == base_ctx + 32 * MIB);

    uint64_t nvml_before = fake_nvml_used;
    uint64_t refusals = limit_refusals(TEST_DEV);
    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 1024 * 1024) ==
            CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(limit_refusals(TEST_DEV) == refusals + 1);
    REQUIRE(fake_stack_limit == 32 * 1024);
    REQUIRE(fake_nvml_used == nvml_before);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 32 * MIB);

    /* The old limit is read after the baseline, under the lock. */
    nvml_samples = 0;
    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 48 * 1024) == CUDA_SUCCESS);
    REQUIRE(nvml_samples_at_get_limit == 1);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 48 * MIB);

    /* No baseline even after retries: the raise is applied as without
     * HAMi-core instead of failing the call. It is not charged, and the
     * 48 MiB charged by earlier raises stays. */
    nvml_samples = 0;
    nvml_fail_sample = 1;
    nvml_fail_count = 100;
    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 64 * 1024) == CUDA_SUCCESS);
    REQUIRE(fake_stack_limit == 64 * 1024);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 48 * MIB);
    REQUIRE(current_context_size() == base_ctx + 48 * MIB);
    nvml_fail_count = 0;
    nvml_fail_sample = 0;

    /* The next measured change charges only its own growth. */
    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 80 * 1024) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 64 * MIB);
    REQUIRE(current_context_size() == base_ctx + 64 * MIB);

    /* No sample after a lower limit, even after retries: it applies and the
     * charge stays, so memory an earlier raise reserved is never left
     * uncharged. */
    nvml_samples = 0;
    nvml_fail_sample = 2;
    nvml_fail_count = 100;
    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 16 * 1024) == CUDA_SUCCESS);
    REQUIRE(fake_stack_limit == 16 * 1024);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 64 * MIB);
    REQUIRE(current_context_size() == base_ctx + 64 * MIB);
    nvml_fail_count = 0;
    nvml_fail_sample = 0;

    /* A raise after that is charged from the limit the driver now has. */
    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 32 * 1024) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 80 * MIB);

    /* Limits that hold no device memory are passed through, unsampled,
     * even when no sample could be taken. */
    nvml_samples = 0;
    nvml_fail_sample = 1;
    nvml_fail_count = 100;
    REQUIRE(cuCtxSetLimit(CU_LIMIT_MAX_L2_FETCH_GRANULARITY, 128) == CUDA_SUCCESS);
    REQUIRE(cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, 2 * MIB) ==
            CUDA_ERROR_UNSUPPORTED_LIMIT);
    REQUIRE(nvml_samples == 0);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 80 * MIB);
    nvml_fail_count = 0;
    nvml_fail_sample = 0;

    /* Over quota and the old limit cannot be restored: the raise stays, so
     * the call succeeds and the raise is charged over quota. */
    fake_refused_stack_limit = 32 * 1024;
    refusals = limit_refusals(TEST_DEV);
    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 1024 * 1024) == CUDA_SUCCESS);
    REQUIRE(limit_refusals(TEST_DEV) == refusals);
    REQUIRE(fake_stack_limit == 1024 * 1024);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 1072 * MIB);
    fake_refused_stack_limit = 0;

    /* Lowering again refunds the measured drop, capped at the charge. */
    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 16 * 1024) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 64 * MIB);

    /* Destroying the context refunds whatever is left, including what the
     * unmeasured changes left charged. */
    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 24 * 1024) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 72 * MIB);
    REQUIRE(cuCtxDestroy_v2(ctx) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base);
    REQUIRE(current_context_size() == base_ctx);
    REQUIRE(oom_check(TEST_DEV, 1) == 0);
    return 0;
}

/* A limit charge only lands on the entry cuCtxSetLimit created before the
 * driver call; without one it is refused and nothing is charged, so no
 * charge is ever left without an owner to refund it. */
static int test_limit_charge_needs_entry(void) {
    CUcontext ctx = (CUcontext)(uintptr_t)0x330;
    uint64_t base = get_gpu_memory_usage(TEST_DEV);
    REQUIRE(module_adjust_limit_reserve(ctx, 0, TEST_DEV, 16 * MIB, 0) ==
            CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base);

    REQUIRE(module_prepare_limit_entry(ctx, 0, TEST_DEV) == 0);
    REQUIRE(module_adjust_limit_reserve(ctx, 0, TEST_DEV, 16 * MIB, 0) ==
            CUDA_SUCCESS);
    REQUIRE(module_adjust_limit_reserve(ctx, 0, TEST_DEV, 8 * MIB, 1) ==
            CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 24 * MIB);
    module_context_destroyed(ctx, 0);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base);
    return 0;
}

/* Another context's teardown between the two samples frees memory the
 * samples see, so the change counts as unmeasured: nothing is refunded or
 * charged from a delta that is not this context's own, and the earlier charge
 * stays. */
static int test_ctx_set_limit_teardown_overlap(void) {
    CUcontext ctx = (CUcontext)(uintptr_t)0x340;
    current_ctx = ctx;
    uint64_t base = get_gpu_memory_usage(TEST_DEV);
    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 32 * 1024) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 32 * MIB);

    /* The stack grows by 16 MiB while another context frees 32 MiB of
     * memory no one charged: the process-wide change is -16 MiB. */
    fake_nvml_used += 32 * MIB;
    fake_teardown_frees = 32 * MIB;
    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 48 * 1024) == CUDA_SUCCESS);
    fake_teardown_frees = 0;
    REQUIRE(fake_stack_limit == 48 * 1024);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 32 * MIB);

    /* Later measured changes are charged normally again. */
    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 64 * 1024) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 48 * MIB);
    REQUIRE(cuCtxDestroy_v2(ctx) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base);
    REQUIRE(oom_check(TEST_DEV, 1) == 0);
    return 0;
}

/* One failed sample is retried, so a single dropped reading neither drops
 * the context's charge nor leaves a change uncharged. The quota is 512 MiB. */
static int test_ctx_set_limit_sample_retry(void) {
    CUcontext ctx = (CUcontext)(uintptr_t)0x350;
    current_ctx = ctx;
    uint64_t base = get_gpu_memory_usage(TEST_DEV);
    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 16 * 1024) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 16 * MIB);

    /* 16 -> 4 with the sample after the change dropped once. */
    nvml_samples = 0;
    nvml_fail_sample = 2;
    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 4 * 1024) == CUDA_SUCCESS);
    nvml_fail_sample = 0;
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 4 * MIB);

    /* 4 -> 16 is charged in full. */
    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 16 * 1024) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 16 * MIB);

    /* The same limit again with the baseline dropped once keeps the charge. */
    nvml_samples = 0;
    nvml_fail_sample = 1;
    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 16 * 1024) == CUDA_SUCCESS);
    nvml_fail_sample = 0;
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 16 * MIB);

    /* A raise with the baseline dropped once is charged. */
    nvml_samples = 0;
    nvml_fail_sample = 1;
    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 32 * 1024) == CUDA_SUCCESS);
    nvml_fail_sample = 0;
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 32 * MIB);

    REQUIRE(cuCtxDestroy_v2(ctx) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base);
    REQUIRE(oom_check(TEST_DEV, 1) == 0);
    return 0;
}

/* Releasing one of two primary context references frees nothing, so a limit
 * change that overlaps it is still measured and keeps its charge. */
static int test_ctx_set_limit_nonfinal_release(void) {
    CUcontext retained = NULL;
    REQUIRE(primary_refcount == 0);
    uint64_t before_retain = get_gpu_memory_usage(TEST_DEV);
    REQUIRE(cuDevicePrimaryCtxRetain(&retained, TEST_DEV) == CUDA_SUCCESS);
    REQUIRE(cuDevicePrimaryCtxRetain(&retained, TEST_DEV) == CUDA_SUCCESS);
    current_ctx = retained;
    uint64_t base = get_gpu_memory_usage(TEST_DEV);

    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 16 * 1024) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 16 * MIB);

    fake_release_primary_during_set = 1;
    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 24 * 1024) == CUDA_SUCCESS);
    REQUIRE(fake_release_primary_during_set == 0);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 24 * MIB);

    /* The same call with no change keeps the charge too. */
    REQUIRE(cuDevicePrimaryCtxRetain(&retained, TEST_DEV) == CUDA_SUCCESS);
    fake_release_primary_during_set = 1;
    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 24 * 1024) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 24 * MIB);

    fake_nvml_used -= 24 * MIB;
    REQUIRE(cuDevicePrimaryCtxRelease_v2(TEST_DEV) == CUDA_SUCCESS);
    REQUIRE(primary_refcount == 0);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == before_retain);
    return 0;
}

/* A teardown that finished while the call waited for the lock is before the
 * baseline, so it does not make the change unmeasured. */
static int test_ctx_set_limit_teardown_before_baseline(void) {
    CUcontext ctx = (CUcontext)(uintptr_t)0x360;
    current_ctx = ctx;
    uint64_t base = get_gpu_memory_usage(TEST_DEV);
    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 16 * 1024) == CUDA_SUCCESS);
    fake_teardown_before_baseline = 1;
    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 32 * 1024) == CUDA_SUCCESS);
    REQUIRE(fake_teardown_before_baseline == 0);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 32 * MIB);
    REQUIRE(cuCtxDestroy_v2(ctx) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base);
    return 0;
}

#if CUDA_VERSION >= 12000
#define LAUNCH1(f) cuLaunchKernel((f), 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL)

/* A kernel that needs more local memory than the stack limit has the limit
 * raised before its launch, through cuCtxSetLimit, so the memory the driver
 * would add at launch is charged to the context. A repeat launch asks the
 * driver nothing, and a kernel with no local memory or one the limit already
 * covers changes nothing. The fake stack costs 1 KiB per byte and starts at
 * the driver's 1 KiB default; quota 512 MiB. */
static int test_launch_local_memory_charge(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    current_ctx = (CUcontext)(uintptr_t)0x400;
    fake_stack_limit = 1024;
    CUfunction big = (CUfunction)(uintptr_t)0x7100;
    CUfunction none = (CUfunction)(uintptr_t)0x7200;
    CUfunction small = (CUfunction)(uintptr_t)0x7300;
    set_fake_local(big, 64 * 1024);
    set_fake_local(small, 16 * 1024);
    uint64_t base = get_gpu_memory_usage(TEST_DEV);
    uint64_t base_ctx = current_context_size();
    int launches = launch_calls;

    REQUIRE(LAUNCH1(none) == CUDA_SUCCESS);
    REQUIRE(fake_stack_limit == 1024);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base);

    REQUIRE(LAUNCH1(big) == CUDA_SUCCESS);
    REQUIRE(fake_stack_limit == 64 * 1024);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 63 * MIB);
    REQUIRE(current_context_size() == base_ctx + 63 * MIB);

    int samples = nvml_samples;
    int attrs = func_attr_calls;
    int sets = ctx_set_limit_calls;
    for (int i = 0; i < 50; i++) {
        REQUIRE(LAUNCH1(big) == CUDA_SUCCESS);
    }
    REQUIRE(nvml_samples == samples);
    REQUIRE(func_attr_calls == attrs);
    REQUIRE(ctx_set_limit_calls == sets);

    REQUIRE(LAUNCH1(small) == CUDA_SUCCESS);
    REQUIRE(ctx_set_limit_calls == sets);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 63 * MIB);
    REQUIRE(launch_calls == launches + 53);
    return 0;
}

/* A raise past the quota refuses the launch on every launch entry point: the
 * kernel never runs, the limit stays, and nothing is charged. */
static int test_launch_local_memory_over_quota(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    current_ctx = (CUcontext)(uintptr_t)0x500;
    fake_stack_limit = 1024;
    CUfunction big = (CUfunction)(uintptr_t)0x7400;
    set_fake_local(big, 1024 * 1024);
    uint64_t base = get_gpu_memory_usage(TEST_DEV);
    uint64_t nvml_before = fake_nvml_used;
    uint64_t refusals = limit_refusals(TEST_DEV);
    int launches = launch_calls;

    REQUIRE(LAUNCH1(big) == CUDA_ERROR_OUT_OF_MEMORY);
    CUlaunchConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.gridDimX = cfg.gridDimY = cfg.gridDimZ = 1;
    cfg.blockDimX = cfg.blockDimY = cfg.blockDimZ = 1;
    REQUIRE(cuLaunchKernelEx(&cfg, big, NULL, NULL) == CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(cuLaunchCooperativeKernel(big, 1, 1, 1, 1, 1, 1, 0, NULL, NULL) ==
            CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(cuLaunchKernel_ptsz(big, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) ==
            CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(launch_calls == launches);
    REQUIRE(fake_stack_limit == 1024);
    REQUIRE(fake_nvml_used == nvml_before);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base);
    REQUIRE(limit_refusals(TEST_DEV) == refusals + 4);
    return 0;
}

/* After the program lowers the limit (refunded by cuCtxSetLimit), the next
 * launch raises and charges it again instead of trusting what it saw. */
static int test_launch_local_memory_after_lowering(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    current_ctx = (CUcontext)(uintptr_t)0x600;
    fake_stack_limit = 1024;
    CUfunction big = (CUfunction)(uintptr_t)0x7500;
    set_fake_local(big, 64 * 1024);
    uint64_t base = get_gpu_memory_usage(TEST_DEV);
    REQUIRE(LAUNCH1(big) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 63 * MIB);
    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 8 * 1024) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 7 * MIB);
    REQUIRE(LAUNCH1(big) == CUDA_SUCCESS);
    REQUIRE(fake_stack_limit == 64 * 1024);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 63 * MIB);
    return 0;
}

/* While a capture is in progress the limit is left alone, since a change
 * could invalidate the capture; the launch is recorded as without HAMi. */
static int test_launch_local_memory_during_capture(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    current_ctx = (CUcontext)(uintptr_t)0x700;
    fake_stack_limit = 1024;
    CUfunction big = (CUfunction)(uintptr_t)0x7600;
    set_fake_local(big, 64 * 1024);
    CUstream s = (CUstream)(uintptr_t)0x77;
    REQUIRE(cuStreamBeginCapture_v2(s, CU_STREAM_CAPTURE_MODE_GLOBAL) == CUDA_SUCCESS);
    int sets = ctx_set_limit_calls;
    REQUIRE(cuLaunchKernel(big, 1, 1, 1, 1, 1, 1, 0, s, NULL, NULL) == CUDA_SUCCESS);
    REQUIRE(ctx_set_limit_calls == sets);
    CUgraph g = NULL;
    (void)cuStreamEndCapture(s, &g);
    return 0;
}

/* The first launch of a library kernel in a context is sampled by
 * module_kernel_first_use, the driver's raise included, so its attribute is
 * not read then (that could load it outside the sample). Later launches find
 * the limit already covering it and charge nothing more. */
static int test_launch_local_memory_first_use(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    reset_fake_libraries();
    current_ctx = (CUcontext)(uintptr_t)0x100;
    CUlibrary lib = NULL;
    CUkernel k = NULL;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryGetKernel(&k, lib, "touch") == CUDA_SUCCESS);
    set_fake_local_handle((CUfunction)k, 64 * 1024, 1);
    lib_first_use_size = 8 * MIB;
    int attrs = func_attr_calls + kernel_attr_calls;
    int sets = ctx_set_limit_calls;
    REQUIRE(LAUNCH1((CUfunction)k) == CUDA_SUCCESS);
    REQUIRE(func_attr_calls + kernel_attr_calls == attrs);
    REQUIRE(ctx_set_limit_calls == sets);
    REQUIRE(library_charge() == 72 * MIB);
    REQUIRE(LAUNCH1((CUfunction)k) == CUDA_SUCCESS);
    REQUIRE(ctx_set_limit_calls == sets);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 72 * MIB);
    return 0;
}

/* The CUDA runtime looks a kernel up (cuKernelGetFunction, its first use
 * here) before launching it by its CUkernel. The launch is then no first use,
 * cuFuncGetAttribute rejects the CUkernel, and its size is read with
 * cuKernelGetAttribute, so the stack raise is charged to the context. */
static int test_launch_local_memory_runtime_kernel(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    reset_fake_libraries();
    current_ctx = (CUcontext)(uintptr_t)0x100;
    fake_stack_limit = 1024;
    CUlibrary lib = NULL;
    CUkernel k = NULL;
    CUfunction f = NULL;
    REQUIRE(cuLibraryLoadData(&lib, "fatbin", NULL, NULL, 0, NULL, NULL, 0) == CUDA_SUCCESS);
    REQUIRE(cuLibraryGetKernel(&k, lib, "touch") == CUDA_SUCCESS);
    set_fake_local_handle((CUfunction)k, 64 * 1024, 1);
    lib_first_use_size = 8 * MIB;
    REQUIRE(cuKernelGetFunction(&f, k) == CUDA_SUCCESS);
    REQUIRE(library_charge() == 8 * MIB);
    uint64_t base_ctx = current_context_size();

    REQUIRE(LAUNCH1((CUfunction)k) == CUDA_SUCCESS);
    REQUIRE(kernel_attr_calls == 1);
    REQUIRE(fake_stack_limit == 64 * 1024);
    REQUIRE(library_charge() == 8 * MIB);
    REQUIRE(current_context_size() == base_ctx + 63 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 71 * MIB);

    REQUIRE(cuLibraryUnload(lib) == CUDA_SUCCESS);
    return 0;
}

/* A launch on a stream of another context raises and charges that context's
 * stack, with that context made current for it and the caller's put back. */
static int test_launch_local_memory_other_context(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    CUcontext mine = (CUcontext)(uintptr_t)0x800;
    other_stream_ctx = (CUcontext)(uintptr_t)0x900;
    current_ctx = other_stream_ctx;
    fake_stack_limit = 1024;
    current_ctx = mine;
    fake_stack_limit = 1024;
    CUfunction big = (CUfunction)(uintptr_t)0x7b00;
    set_fake_local(big, 64 * 1024);
    uint64_t base = get_gpu_memory_usage(TEST_DEV);
    int sets = ctx_set_limit_calls;
    REQUIRE(cuLaunchKernel(big, 1, 1, 1, 1, 1, 1, 0, OTHER_CTX_STREAM, NULL, NULL) ==
            CUDA_SUCCESS);
    REQUIRE(ctx_set_limit_calls == sets + 1);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 63 * MIB);
    REQUIRE(current_ctx == mine);
    REQUIRE(pushed_depth == 0);
    REQUIRE(fake_stack_limit == 1024);
    current_ctx = other_stream_ctx;
    REQUIRE(fake_stack_limit == 64 * 1024);
    current_ctx = mine;
    return 0;
}

/* Retries of a limit sample (LIMIT_SAMPLE_ATTEMPTS in src/cuda/event.c). */
#define LIMIT_SAMPLE_ATTEMPTS_FOR_TEST 3

/* A raise that cannot be measured is charged at the estimate (stack bytes
 * times the threads the device holds), and over the quota it is refused. */
static int test_launch_local_memory_unmeasured(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    current_ctx = (CUcontext)(uintptr_t)0xa00;
    fake_stack_limit = 1024;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuDeviceGetAttribute)].fn_ptr =
        (void *)stub_device_get_attribute;
    CUfunction big = (CUfunction)(uintptr_t)0x7c00;
    CUfunction huge = (CUfunction)(uintptr_t)0x7d00;
    set_fake_local(big, 64 * 1024);
    set_fake_local(huge, 1024 * 1024);
    uint64_t base = get_gpu_memory_usage(TEST_DEV);

    fail_sample_after_launch = 0;
    nvml_fail_sample = nvml_samples + 2;  /* the sample after the raise */
    nvml_fail_count = LIMIT_SAMPLE_ATTEMPTS_FOR_TEST;
    REQUIRE(LAUNCH1(big) == CUDA_SUCCESS);
    nvml_fail_sample = 0;
    nvml_fail_count = 0;
    REQUIRE(fake_stack_limit == 64 * 1024);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 63 * MIB);

    nvml_fail_sample = nvml_samples + 2;
    nvml_fail_count = LIMIT_SAMPLE_ATTEMPTS_FOR_TEST;
    REQUIRE(LAUNCH1(huge) == CUDA_ERROR_OUT_OF_MEMORY);
    nvml_fail_sample = 0;
    nvml_fail_count = 0;
    REQUIRE(fake_stack_limit == 64 * 1024);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 63 * MIB);
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuDeviceGetAttribute)].fn_ptr = NULL;
    return 0;
}

/* While another stream captures, a launch elsewhere is charged the estimate
 * without a limit change (which could invalidate that capture), refused over
 * the quota, and refunded when the driver rejects it. */
static int test_launch_local_memory_other_capture(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    current_ctx = (CUcontext)(uintptr_t)0xb00;
    fake_stack_limit = 1024;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuDeviceGetAttribute)].fn_ptr =
        (void *)stub_device_get_attribute;
    fake_capture_per_stream = 1;
    CUfunction big = (CUfunction)(uintptr_t)0x7e00;
    CUfunction huge = (CUfunction)(uintptr_t)0x7f00;
    set_fake_local(big, 64 * 1024);
    set_fake_local(huge, 1024 * 1024);
    CUstream s = (CUstream)(uintptr_t)0x78;
    REQUIRE(cuStreamBeginCapture_v2(s, CU_STREAM_CAPTURE_MODE_GLOBAL) == CUDA_SUCCESS);
    uint64_t base = get_gpu_memory_usage(TEST_DEV);
    int sets = ctx_set_limit_calls;

    next_launch_result = CUDA_ERROR_INVALID_VALUE;
    REQUIRE(LAUNCH1(big) == CUDA_ERROR_INVALID_VALUE);
    next_launch_result = CUDA_SUCCESS;
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base);

    REQUIRE(LAUNCH1(huge) == CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(fake_stack_limit == 1024);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base);

    REQUIRE(LAUNCH1(big) == CUDA_SUCCESS);
    REQUIRE(ctx_set_limit_calls == sets);
    REQUIRE(fake_stack_limit == 64 * 1024);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 63 * MIB);

    CUgraph g = NULL;
    (void)cuStreamEndCapture(s, &g);
    fake_capture_per_stream = 0;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuDeviceGetAttribute)].fn_ptr = NULL;
    return 0;
}

/* A rejected launch refunds what its raise was charged, not a new
 * estimate: here the estimate is twice the measured raise and the rollback
 * cannot be measured, and the context's earlier charge stays. */
static int test_launch_local_memory_rollback_refunds_charge(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    current_ctx = (CUcontext)(uintptr_t)0xd00;
    fake_stack_limit = 1024;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuDeviceGetAttribute)].fn_ptr =
        (void *)stub_device_get_attribute;
    fake_sm_count = 2;
    CUfunction small = (CUfunction)(uintptr_t)0x8200;
    CUfunction big = (CUfunction)(uintptr_t)0x8300;
    set_fake_local(small, 16 * 1024);
    set_fake_local(big, 64 * 1024);
    uint64_t base = get_gpu_memory_usage(TEST_DEV);
    REQUIRE(LAUNCH1(small) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 15 * MIB);

    next_launch_result = CUDA_ERROR_INVALID_VALUE;
    fake_fail_samples_from_dispatch = 1;
    REQUIRE(LAUNCH1(big) == CUDA_ERROR_INVALID_VALUE);
    next_launch_result = CUDA_SUCCESS;
    nvml_fail_sample = 0;
    nvml_fail_count = 0;
    REQUIRE(fake_stack_limit == 16 * 1024);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 15 * MIB);

    fake_sm_count = 1;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuDeviceGetAttribute)].fn_ptr = NULL;
    return 0;
}

/* While another stream captures, launches that need the same growth before
 * the first one runs are charged it once. A rejected one refunds it only if
 * none of the launches sharing it ran. */
static int test_launch_local_memory_shared_pending_growth(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    current_ctx = (CUcontext)(uintptr_t)0xe00;
    fake_stack_limit = 1024;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuDeviceGetAttribute)].fn_ptr =
        (void *)stub_device_get_attribute;
    fake_capture_per_stream = 1;
    CUfunction big = (CUfunction)(uintptr_t)0x8400;
    set_fake_local(big, 64 * 1024);
    CUstream s = (CUstream)(uintptr_t)0x79;
    REQUIRE(cuStreamBeginCapture_v2(s, CU_STREAM_CAPTURE_MODE_GLOBAL) == CUDA_SUCCESS);
    uint64_t base = get_gpu_memory_usage(TEST_DEV);

    launch_stack_raise_t r1, r2, r3;
    REQUIRE(launch_reserve_local_memory(big, NULL, 0, &r1) == CUDA_SUCCESS);
    REQUIRE(launch_reserve_local_memory(big, NULL, 0, &r2) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 63 * MIB);
    /* r2 runs, r1 is rejected: the growth happened, the charge stays. */
    REQUIRE(launch_finish_local_memory(&r2, CUDA_SUCCESS) == CUDA_SUCCESS);
    REQUIRE(launch_finish_local_memory(&r1, CUDA_ERROR_INVALID_VALUE) ==
            CUDA_ERROR_INVALID_VALUE);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 63 * MIB);

    /* Both rejected, in either order: refunded once, back to the start. */
    REQUIRE(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 1024) == CUDA_SUCCESS);
    base = get_gpu_memory_usage(TEST_DEV);
    REQUIRE(launch_reserve_local_memory(big, NULL, 0, &r1) == CUDA_SUCCESS);
    REQUIRE(launch_reserve_local_memory(big, NULL, 0, &r2) == CUDA_SUCCESS);
    REQUIRE(launch_reserve_local_memory(big, NULL, 0, &r3) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 63 * MIB);
    REQUIRE(launch_finish_local_memory(&r1, CUDA_ERROR_INVALID_VALUE) ==
            CUDA_ERROR_INVALID_VALUE);
    REQUIRE(launch_finish_local_memory(&r3, CUDA_ERROR_INVALID_VALUE) ==
            CUDA_ERROR_INVALID_VALUE);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 63 * MIB);
    REQUIRE(launch_finish_local_memory(&r2, CUDA_ERROR_INVALID_VALUE) ==
            CUDA_ERROR_INVALID_VALUE);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base);

    CUgraph g = NULL;
    (void)cuStreamEndCapture(s, &g);
    fake_capture_per_stream = 0;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuDeviceGetAttribute)].fn_ptr = NULL;
    return 0;
}

/* A launch past the device or kernel limits gets the driver's own error, not
 * an out-of-memory refusal, even when the kernel's stack would not fit the
 * quota: an oversized block, a block past __launch_bounds__, too much
 * dynamic shared memory, a cooperative grid larger than the device holds.
 * The limit is not touched. A valid launch is still refused. */
static int test_launch_local_memory_rejected_by_limits(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    current_ctx = (CUcontext)(uintptr_t)0xf00;
    fake_stack_limit = 1024;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuDeviceGetAttribute)].fn_ptr =
        (void *)stub_device_get_attribute;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuOccupancyMaxActiveBlocksPerMultiprocessor)].fn_ptr =
        (void *)stub_occupancy;
    fake_check_limits = 1;
    CUfunction huge = (CUfunction)(uintptr_t)0x8500;
    set_fake_local(huge, 1024 * 1024);
    fake_limit_fn = huge;
    fake_limit_max_threads = 128;          /* __launch_bounds__(128) */
    fake_limit_max_dyn_shared = 48 * 1024;
    uint64_t base = get_gpu_memory_usage(TEST_DEV);
    uint64_t refusals = limit_refusals(TEST_DEV);
    int sets = ctx_set_limit_calls;

    REQUIRE(cuLaunchKernel(huge, 1, 1, 1, 4096, 1, 1, 0, NULL, NULL, NULL) ==
            CUDA_ERROR_INVALID_VALUE);
    REQUIRE(cuLaunchKernel(huge, 1, 1, 1, 64, 32, 1, 0, NULL, NULL, NULL) ==
            CUDA_ERROR_INVALID_VALUE);
    REQUIRE(cuLaunchKernel(huge, 1, 1, 1, 1, 1, 65, 0, NULL, NULL, NULL) ==
            CUDA_ERROR_INVALID_VALUE);
    REQUIRE(cuLaunchKernel(huge, 1, 65536, 1, 1, 1, 1, 0, NULL, NULL, NULL) ==
            CUDA_ERROR_INVALID_VALUE);
    REQUIRE(cuLaunchKernel(huge, 1, 1, 1, 256, 1, 1, 0, NULL, NULL, NULL) ==
            CUDA_ERROR_INVALID_VALUE);
    REQUIRE(cuLaunchKernel(huge, 1, 1, 1, 128, 1, 1, 128 * 1024, NULL, NULL, NULL) ==
            CUDA_ERROR_INVALID_VALUE);
    REQUIRE(cuLaunchKernel_ptsz(huge, 1, 1, 1, 256, 1, 1, 0, NULL, NULL, NULL) ==
            CUDA_ERROR_INVALID_VALUE);
    CUlaunchConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.gridDimX = cfg.gridDimY = cfg.gridDimZ = 1;
    cfg.blockDimX = 4096;
    cfg.blockDimY = cfg.blockDimZ = 1;
    REQUIRE(cuLaunchKernelEx(&cfg, huge, NULL, NULL) == CUDA_ERROR_INVALID_VALUE);
    cfg.blockDimX = 128;
    cfg.sharedMemBytes = 128 * 1024;
    REQUIRE(cuLaunchKernelEx(&cfg, huge, NULL, NULL) == CUDA_ERROR_INVALID_VALUE);
    REQUIRE(cuLaunchCooperativeKernel(huge, 1, 1, 1, 256, 1, 1, 0, NULL, NULL) ==
            CUDA_ERROR_INVALID_VALUE);
    /* One SM holds 2 blocks: a cooperative grid of 3 cannot run. */
    REQUIRE(cuLaunchCooperativeKernel(huge, 3, 1, 1, 128, 1, 1, 0, NULL, NULL) ==
            CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE);
    CUlaunchAttribute coop;
    memset(&coop, 0, sizeof(coop));
    coop.id = CU_LAUNCH_ATTRIBUTE_COOPERATIVE;
    coop.value.cooperative = 1;
    cfg.gridDimX = 3;
    cfg.sharedMemBytes = 0;
    cfg.attrs = &coop;
    cfg.numAttrs = 1;
    REQUIRE(cuLaunchKernelEx(&cfg, huge, NULL, NULL) == CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE);
    REQUIRE(ctx_set_limit_calls == sets);
    REQUIRE(fake_stack_limit == 1024);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base);
    REQUIRE(limit_refusals(TEST_DEV) == refusals);

    /* Within the limits the launch is valid, and its stack does not fit. */
    REQUIRE(cuLaunchKernel(huge, 1, 1, 1, 128, 1, 1, 48 * 1024, NULL, NULL, NULL) ==
            CUDA_ERROR_OUT_OF_MEMORY);
    cfg.gridDimX = 2;
    REQUIRE(cuLaunchKernelEx(&cfg, huge, NULL, NULL) == CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(cuLaunchCooperativeKernel(huge, 2, 1, 1, 128, 1, 1, 0, NULL, NULL) ==
            CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(limit_refusals(TEST_DEV) == refusals + 3);
    REQUIRE(fake_stack_limit == 1024);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base);

    fake_check_limits = 0;
    fake_limit_fn = NULL;
    fake_limit_max_threads = 0;
    fake_limit_max_dyn_shared = -1;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuOccupancyMaxActiveBlocksPerMultiprocessor)].fn_ptr =
        NULL;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuDeviceGetAttribute)].fn_ptr = NULL;
    return 0;
}

/* A limit another thread sets while the launch is dispatched is kept when
 * the launch fails: the rollback only undoes this launch's own raise. */
static int test_launch_local_memory_rollback_keeps_other_change(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    current_ctx = (CUcontext)(uintptr_t)0xc00;
    fake_stack_limit = 1024;
    CUfunction big = (CUfunction)(uintptr_t)0x8100;
    set_fake_local(big, 64 * 1024);
    fake_set_stack_during_launch = 128 * 1024;
    next_launch_result = CUDA_ERROR_INVALID_VALUE;
    REQUIRE(LAUNCH1(big) == CUDA_ERROR_INVALID_VALUE);
    next_launch_result = CUDA_SUCCESS;
    REQUIRE(fake_stack_limit == 128 * 1024);
    return 0;
}

/* A launch the driver rejects leaves the stack as without HAMi. An empty grid
 * or block is passed through, so it gets the driver's INVALID_VALUE even when
 * the kernel's stack would not fit the quota. A launch the driver rejects
 * after the raise gets the old limit back and the charge refunded. */
static int test_launch_local_memory_invalid_launch(void) {
    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    current_ctx = (CUcontext)(uintptr_t)0x700;
    fake_stack_limit = 1024;
    CUfunction huge = (CUfunction)(uintptr_t)0x7900;
    CUfunction big = (CUfunction)(uintptr_t)0x7a00;
    set_fake_local(huge, 1024 * 1024);
    set_fake_local(big, 64 * 1024);
    uint64_t base = get_gpu_memory_usage(TEST_DEV);
    uint64_t refusals = limit_refusals(TEST_DEV);
    int sets = ctx_set_limit_calls;

    CUlaunchConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.gridDimX = 0;
    cfg.gridDimY = cfg.gridDimZ = 1;
    cfg.blockDimX = cfg.blockDimY = cfg.blockDimZ = 1;
    CUfunction fns[2] = {huge, big};
    for (int i = 0; i < 2; i++) {
        REQUIRE(cuLaunchKernel(fns[i], 0, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) ==
                CUDA_ERROR_INVALID_VALUE);
        REQUIRE(cuLaunchKernel(fns[i], 1, 1, 1, 1, 0, 1, 0, NULL, NULL, NULL) ==
                CUDA_ERROR_INVALID_VALUE);
        REQUIRE(cuLaunchKernelEx(&cfg, fns[i], NULL, NULL) == CUDA_ERROR_INVALID_VALUE);
        REQUIRE(cuLaunchCooperativeKernel(fns[i], 1, 1, 0, 1, 1, 1, 0, NULL, NULL) ==
                CUDA_ERROR_INVALID_VALUE);
        REQUIRE(cuLaunchKernel_ptsz(fns[i], 0, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) ==
                CUDA_ERROR_INVALID_VALUE);
    }
    REQUIRE(ctx_set_limit_calls == sets);
    REQUIRE(fake_stack_limit == 1024);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base);
    REQUIRE(limit_refusals(TEST_DEV) == refusals);

    /* Rejected after the raise, e.g. for too many threads per block. */
    cfg.gridDimX = 1;
    next_launch_result = CUDA_ERROR_INVALID_VALUE;
    REQUIRE(LAUNCH1(big) == CUDA_ERROR_INVALID_VALUE);
    REQUIRE(fake_stack_limit == 1024);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base);
    REQUIRE(cuLaunchKernelEx(&cfg, big, NULL, NULL) == CUDA_ERROR_INVALID_VALUE);
    REQUIRE(cuLaunchCooperativeKernel(big, 1, 1, 1, 1, 1, 1, 0, NULL, NULL) ==
            CUDA_ERROR_INVALID_VALUE);
    REQUIRE(fake_stack_limit == 1024);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base);
    next_launch_result = CUDA_SUCCESS;

    /* A valid launch afterwards raises and charges it again. */
    REQUIRE(LAUNCH1(big) == CUDA_SUCCESS);
    REQUIRE(fake_stack_limit == 64 * 1024);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == base + 63 * MIB);
    return 0;
}
#endif

static int run_tests(void) {
    CUcontext ctx_a = (CUcontext)(uintptr_t)0x100;
    CUcontext ctx_b = (CUcontext)(uintptr_t)0x200;
    CUmodule m1 = NULL, m2 = NULL, m3 = NULL, m4 = NULL;

    REQUIRE(set_current_device_memory_limit(TEST_DEV, 512 * MIB) == 0);
    current_ctx = ctx_a;

    /* Warn once per run of failed samples. A valid zero baseline restores accounting. */
    next_module_size = 64 * MIB;
    REQUIRE(check_pre_load_sample(1, 1) == 0);
    REQUIRE(check_pre_load_sample(1, 0) == 0);
    REQUIRE(check_pre_load_sample(0, 0) == 0);
    REQUIRE(check_pre_load_sample(1, 1) == 0);

    /* 1. All four cuModuleLoad* entry points charge module_size and unload releases. */
    next_module_size = 64 * MIB;
    REQUIRE(cuModuleLoad(&m1, "a.cubin") == CUDA_SUCCESS && m1 != NULL);
    next_module_size = 96 * MIB;
    REQUIRE(cuModuleLoadData(&m2, "ptx") == CUDA_SUCCESS && m2 != NULL);
    next_module_size = 32 * MIB;
    REQUIRE(cuModuleLoadDataEx(&m3, "ptx", 0, NULL, NULL) == CUDA_SUCCESS && m3 != NULL);
    next_module_size = 48 * MIB;
    REQUIRE(cuModuleLoadFatBinary(&m4, "fatbin") == CUDA_SUCCESS && m4 != NULL);
    REQUIRE(current_module_size() == 240 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 240 * MIB);

    REQUIRE(cuModuleUnload(m1) == CUDA_SUCCESS);
    REQUIRE(cuModuleUnload(m2) == CUDA_SUCCESS);
    REQUIRE(cuModuleUnload(m3) == CUDA_SUCCESS);
    REQUIRE(cuModuleUnload(m4) == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 0);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);

    /* 2. Concurrent tracked data allocation during load cancels out cleanly. */
    next_module_size = 128 * MIB;
    concurrent_data_alloc_during_load = 200 * MIB;
    REQUIRE(cuModuleLoadData(&m1, "ptx") == CUDA_SUCCESS);
    concurrent_data_alloc_during_load = 0;
    REQUIRE(current_module_size() == 128 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 328 * MIB);
    rm_gpu_device_memory_usage(getpid(), TEST_DEV, 200 * MIB, 2);
    fake_nvml_used -= 200 * MIB;
    REQUIRE(cuModuleUnload(m1) == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 0);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);

    /* 2b. Reservation still in flight when module load starts is drained first. */
    size_t inflight_bytes = 200 * MIB;
    pthread_t worker;
    void *worker_ret = NULL;
    pthread_mutex_lock(&inflight_gate);
    inflight_reserved = 0;
    pthread_mutex_unlock(&inflight_gate);
    REQUIRE(pthread_create(&worker, NULL, inflight_reservation_worker,
                           &inflight_bytes) == 0);
    pthread_mutex_lock(&inflight_gate);
    while (!inflight_reserved) {
        pthread_cond_wait(&inflight_cond, &inflight_gate);
    }
    int resv = inflight_reserved;
    pthread_mutex_unlock(&inflight_gate);
    REQUIRE(resv == 1);

    next_module_size = 128 * MIB;
    REQUIRE(cuModuleLoadData(&m1, "ptx_inflight_pre") == CUDA_SUCCESS);
    REQUIRE(pthread_join(worker, &worker_ret) == 0 && worker_ret == NULL);
    REQUIRE(current_module_size() == 128 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 328 * MIB);
    release_device_memory(TEST_DEV, inflight_bytes);
    fake_nvml_used -= inflight_bytes;
    REQUIRE(cuModuleUnload(m1) == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 0);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);

    /* 2c. Reservation still in flight before post-load sample is drained first. */
    next_module_size = 128 * MIB;
    spawn_inflight_during_load = 160 * MIB;
    midload_worker_active = 0;
    REQUIRE(cuModuleLoadData(&m1, "ptx_inflight_post") == CUDA_SUCCESS);
    REQUIRE(midload_worker_active == 1);
    REQUIRE(pthread_join(midload_worker, &worker_ret) == 0 && worker_ret == NULL);
    midload_worker_active = 0;
    REQUIRE(current_module_size() == 128 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 288 * MIB);
    release_device_memory(TEST_DEV, spawn_inflight_during_load);
    fake_nvml_used -= spawn_inflight_during_load;
    spawn_inflight_during_load = 0;
    REQUIRE(cuModuleUnload(m1) == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 0);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);

    /* 2d. Blocked native cuStreamSynchronize must not stall module load or peer sync. */
    pthread_mutex_lock(&inflight_gate);
    stream_sync_entered = 0;
    stream_sync_hold = 1;
    pthread_mutex_unlock(&inflight_gate);
    REQUIRE(pthread_create(&worker, NULL, blocked_stream_sync_worker, NULL) == 0);
    pthread_mutex_lock(&inflight_gate);
    while (!stream_sync_entered) {
        pthread_cond_wait(&inflight_cond, &inflight_gate);
    }
    pthread_mutex_unlock(&inflight_gate);

    next_module_size = 128 * MIB;
    REQUIRE(cuModuleLoadData(&m1, "ptx_stream_sync_unblocked") == CUDA_SUCCESS);
    REQUIRE(cuStreamSynchronize((CUstream)(uintptr_t)0x2) == CUDA_SUCCESS);
    pthread_mutex_lock(&inflight_gate);
    stream_sync_hold = 0;
    pthread_cond_broadcast(&inflight_cond);
    pthread_mutex_unlock(&inflight_gate);
    REQUIRE(pthread_join(worker, &worker_ret) == 0 && worker_ret == NULL);
    REQUIRE(current_module_size() == 128 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 128 * MIB);
    REQUIRE(cuModuleUnload(m1) == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 0);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);

    /* 2e. Mid-load cuGraphLaunch is serialized until after module load completes. */
    next_module_size = 128 * MIB;
    spawn_graph_launch_during_load = 180 * MIB;
    midload_worker_active = 0;
    REQUIRE(cuModuleLoadData(&m1, "ptx_graph_midload") == CUDA_SUCCESS);
    REQUIRE(midload_worker_active == 1);
    REQUIRE(pthread_join(midload_worker, &worker_ret) == 0 && worker_ret == NULL);
    midload_worker_active = 0;
    REQUIRE(current_module_size() == 128 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 128 * MIB);
    REQUIRE(fake_nvml_used == (128 + 180) * MIB);
    fake_nvml_used -= spawn_graph_launch_during_load;
    spawn_graph_launch_during_load = 0;
    graph_launch_nvml_bytes = 0;
    REQUIRE(cuModuleUnload(m1) == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 0);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);

    /* 2f. Stream/ctx syncs during native module load must not deadlock. */
    next_module_size = 128 * MIB;
    sync_during_native_load = 1;
    REQUIRE(cuModuleLoadData(&m1, "ptx_sync_no_deadlock") == CUDA_SUCCESS);
    sync_during_native_load = 0;
    REQUIRE(current_module_size() == 128 * MIB);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 128 * MIB);
    REQUIRE(cuModuleUnload(m1) == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 0);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);

    /* 2g. Mid-load cuMemFreeAsync does not inflate module charge. */
    CUdeviceptr async_ptr = 0;
    fake_pool_reserved_high = 0;
    REQUIRE(allocate_async_raw(&async_ptr, 200 * MIB,
                               (CUstream)(uintptr_t)0x1) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 200 * MIB);
    REQUIRE(fake_nvml_used == 200 * MIB);

    next_module_size = 128 * MIB;
    spawn_async_free_during_load = async_ptr;
    midload_worker_active = 0;
    REQUIRE(cuModuleLoadData(&m1, "ptx_async_free_midload") == CUDA_SUCCESS);
    REQUIRE(midload_worker_active == 1);
    REQUIRE(pthread_join(midload_worker, &worker_ret) == 0 && worker_ret == NULL);
    midload_worker_active = 0;
    spawn_async_free_during_load = 0;
    REQUIRE(current_module_size() == 128 * MIB);
    /* The pool keeps the freed 200 MiB until a trim releases it. */
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == (128 + 200) * MIB);
    fake_nvml_used -= 200 * MIB;
    fake_pool_reserved_high = 0;
    REQUIRE(cuMemPoolTrimTo((CUmemoryPool)(uintptr_t)0x777, 0) == CUDA_SUCCESS);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 128 * MIB);
    REQUIRE(cuModuleUnload(m1) == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 0);
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 0);

    /* 3. Quota exceeded rolls back via native cuModuleUnload and returns OOM. */
    next_module_size = 300 * MIB;
    REQUIRE(cuModuleLoadData(&m1, "fits") == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 300 * MIB);

    int prev_unloads = unload_calls;
    m2 = (CUmodule)(uintptr_t)0xdead;
    REQUIRE(cuModuleLoadData(&m2, "overflows") == CUDA_ERROR_OUT_OF_MEMORY);
    REQUIRE(m2 == NULL);
    REQUIRE(unload_calls == prev_unloads + 1);
    REQUIRE(fake_nvml_used == 300 * MIB);
    REQUIRE(current_module_size() == 300 * MIB);
    REQUIRE(cuModuleUnload(m1) == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 0);

    /* 4. cuCtxDestroy_v2 releases modules in that context only. */
    current_ctx = ctx_a;
    next_module_size = 120 * MIB;
    REQUIRE(cuModuleLoadData(&m1, "ctx_a_mod") == CUDA_SUCCESS);
    current_ctx = ctx_b;
    next_module_size = 80 * MIB;
    REQUIRE(cuModuleLoadData(&m2, "ctx_b_mod") == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 200 * MIB);

    fake_nvml_used -= 120 * MIB;
    REQUIRE(cuCtxDestroy_v2(ctx_a) == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 80 * MIB);
    fake_nvml_used -= 80 * MIB;
    REQUIRE(cuCtxDestroy_v2(ctx_b) == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 0);

    /* 5. Primary context release (on last ref) and reset clean up modules. */
    CUcontext retained = NULL;
    REQUIRE(cuDevicePrimaryCtxRetain(&retained, TEST_DEV) == CUDA_SUCCESS);
    REQUIRE(cuDevicePrimaryCtxRetain(&retained, TEST_DEV) == CUDA_SUCCESS);
    next_module_size = 150 * MIB;
    REQUIRE(cuModuleLoadData(&m1, "primary_mod") == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 150 * MIB);

    REQUIRE(cuDevicePrimaryCtxRelease_v2(TEST_DEV) == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 150 * MIB);
    fake_nvml_used -= 150 * MIB;
    REQUIRE(cuDevicePrimaryCtxRelease_v2(TEST_DEV) == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 0);

    REQUIRE(cuDevicePrimaryCtxRetain(&retained, TEST_DEV) == CUDA_SUCCESS);
    next_module_size = 110 * MIB;
    REQUIRE(cuModuleLoadData(&m1, "reset_mod") == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 110 * MIB);
    fake_nvml_used -= 110 * MIB;
    REQUIRE(cuDevicePrimaryCtxReset_v2(TEST_DEV) == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 0);

    /* A reset through the legacy entry point cuGetProcAddress hands
     * cudaDeviceReset calls the driver's legacy reset and refunds too. */
    next_module_size = 70 * MIB;
    REQUIRE(cuModuleLoadData(&m1, "legacy_reset_mod") == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 70 * MIB);
    fake_nvml_used -= 70 * MIB;
    CUresult (*legacy_reset)(CUdevice) =
        (CUresult (*)(CUdevice))primary_context_reset_legacy(
            (void *)stub_legacy_primary_ctx_reset);
    REQUIRE(legacy_reset != NULL);
    v2_resets = legacy_resets = 0;
    REQUIRE(legacy_reset(TEST_DEV) == CUDA_SUCCESS);
    REQUIRE(legacy_resets == 1 && v2_resets == 0);
    REQUIRE(current_module_size() == 0);

    next_module_size = 90 * MIB;
    REQUIRE(cuModuleLoadData(&m1, "post_reset_mod") == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 90 * MIB);
    fake_nvml_used -= 90 * MIB;
    REQUIRE(cuDevicePrimaryCtxRelease_v2(TEST_DEV) == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 0);

    /* 6. Forked child drops inherited entries automatically via pthread_atfork. */
    current_ctx = ctx_a;
    next_module_size = 140 * MIB;
    REQUIRE(cuModuleLoadData(&m1, "parent_mod") == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 140 * MIB);

    pid_t child = fork();
    REQUIRE(child >= 0);
    if (child == 0) {
        module_release_unloaded(m1);
        _exit(0);
    }
    int status = 0;
    REQUIRE(waitpid(child, &status, 0) == child);
    REQUIRE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    REQUIRE(current_module_size() == 140 * MIB);
    REQUIRE(cuModuleUnload(m1) == CUDA_SUCCESS);
    REQUIRE(current_module_size() == 0);

    /* 7. Cancelling waiting gate threads leaves both gates usable. */
    memory_sampling_enter();
    pthread_mutex_lock(&inflight_gate);
    cancel_worker_ready = 0;
    pthread_mutex_unlock(&inflight_gate);
    REQUIRE(pthread_create(&worker, NULL, blocked_mem_op_worker, NULL) == 0);
    pthread_mutex_lock(&inflight_gate);
    while (!cancel_worker_ready) {
        pthread_cond_wait(&inflight_cond, &inflight_gate);
    }
    pthread_mutex_unlock(&inflight_gate);
    usleep(10000);
    REQUIRE(pthread_cancel(worker) == 0);
    REQUIRE(pthread_join(worker, &worker_ret) == 0 &&
            worker_ret == PTHREAD_CANCELED);
    memory_sampling_leave();
    memory_op_enter();
    memory_op_leave();

    module_graph_quiesce_enter();
    pthread_mutex_lock(&inflight_gate);
    cancel_worker_ready = 0;
    pthread_mutex_unlock(&inflight_gate);
    REQUIRE(pthread_create(&worker, NULL, blocked_mod_graph_worker, NULL) == 0);
    pthread_mutex_lock(&inflight_gate);
    while (!cancel_worker_ready) {
        pthread_cond_wait(&inflight_cond, &inflight_gate);
    }
    pthread_mutex_unlock(&inflight_gate);
    usleep(10000);
    REQUIRE(pthread_cancel(worker) == 0);
    REQUIRE(pthread_join(worker, &worker_ret) == 0 &&
            worker_ret == PTHREAD_CANCELED);
    module_graph_quiesce_leave();
    module_graph_enter();
    module_graph_leave();

    /* 8. Cancelling a sync while its bookkeeping waits on the shared-region
     *    semaphore still finishes the bookkeeping and releases graph_mutex
     *    and the memory-operation gate. */
    int stream_rc = run_canceled_sync_isolated(canceled_stream_sync_worker);
    int ctx_rc = run_canceled_sync_isolated(canceled_ctx_sync_worker);
    /* Same for a graph launch (module graph gate) and a stream destroy
     * (graph_mutex only). */
    int launch_rc = run_canceled_sync_isolated(canceled_graph_launch_worker);
    int destroy_rc = run_canceled_sync_isolated(canceled_stream_destroy_worker);
    REQUIRE(stream_rc == 0 && ctx_rc == 0 && launch_rc == 0 && destroy_rc == 0);

    /* 9. Nested gate entries keep cancellation off until the outermost leave. */
    REQUIRE(run_gate_cancel_state() == 0);

    /* 10. A cancel during the unload refund still gives the quota back. */
    REQUIRE(run_canceled_unload_isolated() == 0);

    /* 11-16. Post-load cancel, nested gate reentrancy, and remaining graph/oom
     *        sampling boundaries (run all isolated so every case reports). */
    int extra_fails = 0;
    extra_fails += run_isolated_case(test_b1_post_load_sampling_cancel,
                                     "b1_post_load_sampling_cancel");
    extra_fails += run_isolated_case(test_b1_post_load_admission_cancel,
                                     "b1_post_load_admission_cancel");
    extra_fails += run_isolated_case(test_b1_pre_load_cancel_responsive,
                                     "b1_pre_load_cancel_responsive");
    extra_fails += run_isolated_case(test_b2_nested_mem_op_no_deadlock,
                                     "b2_nested_mem_op_no_deadlock");
    extra_fails += run_isolated_case(test_b2_nested_mod_graph_no_deadlock,
                                     "b2_nested_mod_graph_no_deadlock");
    extra_fails += run_isolated_case(test_b3_mem_free_persistent_graph_atomic,
                                     "b3_mem_free_persistent_graph_atomic");
    extra_fails += run_isolated_case(test_b4_end_capture_gated,
                                     "b4_end_capture_gated");
#if CUDA_VERSION >= 13000
    extra_fails += run_isolated_case(test_b5_child_graph_move_gated,
                                     "b5_child_graph_move_gated");
#endif
    extra_fails += run_isolated_case(test_b6_check_oom_trim_atomic,
                                     "b6_check_oom_trim_atomic");
    extra_fails += run_isolated_case(test_async_alloc_not_held_by_slow_load,
                                     "async_alloc_not_held_by_slow_load");
    extra_fails += run_isolated_case(test_pool_release_during_load, "pool_release_during_load");
    extra_fails += run_isolated_case(test_nonpool_free_during_load, "nonpool_free_during_load");
#if CUDA_VERSION >= 12000
    extra_fails += run_isolated_case(test_l1_eager_library_load, "l1_eager_library_load");
    extra_fails += run_isolated_case(test_l2_eager_library_over_limit,
                                     "l2_eager_library_over_limit");
    extra_fails += run_isolated_case(test_l3_lazy_first_launch, "l3_lazy_first_launch");
    extra_fails += run_isolated_case(test_l4_other_launch_entry_points,
                                     "l4_other_launch_entry_points");
    extra_fails += run_isolated_case(test_l5_kernel_get_function, "l5_kernel_get_function");
    extra_fails += run_isolated_case(test_l6_lazy_past_limit_is_charged,
                                     "l6_lazy_past_limit_is_charged");
    extra_fails += run_isolated_case(test_l7_per_context_and_teardown,
                                     "l7_per_context_and_teardown");
    extra_fails += run_isolated_case(test_l8_failed_and_unrelated_launches,
                                     "l8_failed_and_unrelated_launches");
    extra_fails += run_isolated_case(test_l9_concurrent_first_launch,
                                     "l9_concurrent_first_launch");
    extra_fails += run_isolated_case(test_l10_eager_then_launch_no_double_charge,
                                     "l10_eager_then_launch_no_double_charge");
    extra_fails += run_isolated_case(test_l11_load_without_context,
                                     "l11_load_without_context");
    extra_fails += run_isolated_case(test_l12_launch_uses_stream_context,
                                     "l12_launch_uses_stream_context");
    extra_fails += run_isolated_case(test_l14_eager_load_split_among_contexts,
                                     "l14_eager_load_split_among_contexts");
    extra_fails += run_isolated_case(test_l15_eager_load_destroy_loading_context,
                                     "l15_eager_load_destroy_loading_context");
    extra_fails += run_isolated_case(test_l16_lazy_load_not_split, "l16_lazy_load_not_split");
    extra_fails += sweep_alloc_failures(eager_split_alloc_case, 12, "l17_eager_split_alloc");
    extra_fails += run_isolated_case(test_l18_eager_load_without_current_context,
                                     "l18_eager_load_without_current_context");
    extra_fails += run_isolated_case(test_l19_eager_library_in_later_context,
                                     "l19_eager_library_in_later_context");
    extra_fails += run_isolated_case(test_green_eager_library_in_later_context,
                                     "green_eager_library_in_later_context");
    extra_fails += run_isolated_case(test_l20_failed_sample_after_first_use,
                                     "l20_failed_sample_after_first_use");
    extra_fails += sweep_alloc_failures(first_use_alloc_case, 8, "l21_first_use_alloc");
    extra_fails += run_isolated_case(test_l22_library_global_lookup,
                                     "l22_library_global_lookup");
    extra_fails += run_isolated_case(test_l23_eager_load_many_contexts,
                                     "l23_eager_load_many_contexts");
    extra_fails += run_isolated_case(test_l24_eager_library_on_other_device,
                                     "l24_eager_library_on_other_device");
    extra_fails += run_isolated_case(test_l25_context_waits_for_eager_load,
                                     "l25_context_waits_for_eager_load");
    extra_fails += sweep_alloc_failures(primary_retain_alloc_case, 10, "l26_primary_retain_alloc");
    extra_fails += run_isolated_case(test_l27_pending_uses_on_one_device,
                                     "l27_pending_uses_on_one_device");
    extra_fails += run_isolated_case(test_l28_eager_load_failed_sample,
                                     "l28_eager_load_failed_sample");
    extra_fails += run_isolated_case(test_l29_failed_rollback_keeps_library,
                                     "l29_failed_rollback_keeps_library");
    extra_fails += sweep_alloc_failures(global_lookup_alloc_case, 8, "l30_global_lookup_alloc");
    extra_fails += run_isolated_case(test_l31_context_destroy_waits_for_eager_load,
                                     "l31_context_destroy_waits_for_eager_load");
    extra_fails += run_isolated_case(test_l32_loads_not_starved_by_context_churn,
                                     "l32_loads_not_starved_by_context_churn");
    extra_fails += run_isolated_case(test_l33_eager_load_pool_release_during_load,
                                     "l33_eager_load_pool_release_during_load");
    extra_fails += run_isolated_case(test_l34_eager_load_raw_baseline_after_pool_release,
                                     "l34_eager_load_raw_baseline_after_pool_release");
    extra_fails += run_isolated_case(test_l35_eager_pending_pool_refund_before_resolve,
                                     "l35_eager_pending_pool_refund_before_resolve");
    extra_fails += run_isolated_case(test_l36_eager_pending_pool_refund_after_resolve,
                                     "l36_eager_pending_pool_refund_after_resolve");
    extra_fails += run_isolated_case(test_l37_eager_pending_raw_resolver,
                                     "l37_eager_pending_raw_resolver");
    extra_fails += run_isolated_case(test_l38_module_pending_raw_limit_resolver,
                                     "l38_module_pending_raw_limit_resolver");
    extra_fails += run_isolated_case(test_l39_eager_pending_raw_resolver_after_refund,
                                     "l39_eager_pending_raw_resolver_after_refund");
    extra_fails += run_isolated_case(test_l40_pooled_pending_defers_without_pool_snapshot,
                                     "l40_pooled_pending_defers_without_pool_snapshot");
    extra_fails += run_isolated_case(test_l41_module_pending_raw_limit_resolver_after_refund,
                                     "l41_module_pending_raw_limit_resolver_after_refund");
#if CUDA_VERSION >= 12040
    extra_fails += run_isolated_case(test_l13_enumerated_kernels, "l13_enumerated_kernels");
#endif
#endif
    extra_fails += run_isolated_case(test_ctx_set_limit_charge,
                                     "ctx_set_limit_charge");
    extra_fails += run_isolated_case(test_ctx_set_limit_teardown_overlap,
                                     "ctx_set_limit_teardown_overlap");
    extra_fails += run_isolated_case(test_limit_charge_needs_entry,
                                     "limit_charge_needs_entry");
    extra_fails += run_isolated_case(test_ctx_set_limit_sample_retry,
                                     "ctx_set_limit_sample_retry");
    extra_fails += run_isolated_case(test_ctx_set_limit_nonfinal_release,
                                     "ctx_set_limit_nonfinal_release");
    extra_fails += run_isolated_case(test_ctx_set_limit_teardown_before_baseline,
                                     "ctx_set_limit_teardown_before_baseline");
#if CUDA_VERSION >= 12000
    extra_fails += run_isolated_case(test_launch_local_memory_charge,
                                     "launch_local_memory_charge");
    extra_fails += run_isolated_case(test_launch_local_memory_over_quota,
                                     "launch_local_memory_over_quota");
    extra_fails += run_isolated_case(test_launch_local_memory_after_lowering,
                                     "launch_local_memory_after_lowering");
    extra_fails += run_isolated_case(test_launch_local_memory_during_capture,
                                     "launch_local_memory_during_capture");
    extra_fails += run_isolated_case(test_launch_local_memory_first_use,
                                     "launch_local_memory_first_use");
    extra_fails += run_isolated_case(test_launch_local_memory_runtime_kernel,
                                     "launch_local_memory_runtime_kernel");
    extra_fails += run_isolated_case(test_launch_local_memory_invalid_launch,
                                     "launch_local_memory_invalid_launch");
    extra_fails += run_isolated_case(test_launch_local_memory_other_context,
                                     "launch_local_memory_other_context");
    extra_fails += run_isolated_case(test_launch_local_memory_unmeasured,
                                     "launch_local_memory_unmeasured");
    extra_fails += run_isolated_case(test_launch_local_memory_other_capture,
                                     "launch_local_memory_other_capture");
    extra_fails += run_isolated_case(test_launch_local_memory_rollback_keeps_other_change,
                                     "launch_local_memory_rollback_keeps_other_change");
    extra_fails += run_isolated_case(test_launch_local_memory_rollback_refunds_charge,
                                     "launch_local_memory_rollback_refunds_charge");
    extra_fails += run_isolated_case(test_launch_local_memory_shared_pending_growth,
                                     "launch_local_memory_shared_pending_growth");
    extra_fails += run_isolated_case(test_launch_local_memory_rejected_by_limits,
                                     "launch_local_memory_rejected_by_limits");
#endif
    extra_fails += run_isolated_case(test_ctx_set_limit_malloc_heap,
                                     "ctx_set_limit_malloc_heap");
    extra_fails += run_isolated_case(test_ctx_set_limit_malloc_heap_first_launch,
                                     "ctx_set_limit_malloc_heap_first_launch");
    extra_fails += run_isolated_case(test_green_context_keeps_its_charges,
                                     "green_context_keeps_its_charges");
    extra_fails += run_isolated_case(test_green_context_keeps_pending_first_use,
                                     "green_context_keeps_pending_first_use");
    REQUIRE(extra_fails == 0);

    return 0;
}

int main(void) {
    char cache_path[128];
    snprintf(cache_path, sizeof(cache_path),
             "/tmp/test_module_accounting_%d.cache", (int)getpid());
    setenv("CUDA_DEVICE_MEMORY_SHARED_CACHE", cache_path, 1);
    g_cache_path = cache_path;
    /* The refusal checks use the map, which an inherited UUID list disables. */
    unsetenv("CUDA_VISIBLE_DEVICES");

    init_stub_table();
    allocator_init();
    ensure_initialized();
    ensure_hostpid();

    int rc = run_tests();
    unlink(cache_path);
    if (rc == 0) {
        printf("PASS\n");
    }
    return rc;
}
