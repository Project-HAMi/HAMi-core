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

void ensure_hostpid(void) {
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
static int fail_next_nvml_sample;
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

static CUresult stub_ctx_destroy(CUcontext ctx) {
    if (ctx == NULL) {
        return CUDA_ERROR_INVALID_CONTEXT;
    }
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

static CUresult stub_primary_ctx_reset(CUdevice dev) {
    if (dev != TEST_DEV) {
        return CUDA_ERROR_INVALID_DEVICE;
    }
    primary_ctx_gen++;
    return CUDA_SUCCESS;
}

static CUresult stub_stream_get_ctx(CUstream stream, CUcontext *pctx) {
    if (stream == (CUstream)(uintptr_t)0x3) {
        maybe_wait_on_shrreg();
    }
    *pctx = current_ctx;
    return CUDA_SUCCESS;
}

static CUresult stub_stream_synchronize(CUstream stream) {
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

static CUresult stub_stream_begin_capture(CUstream stream,
                                          CUstreamCaptureMode mode) {
    (void)stream;
    (void)mode;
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
    if (attr == CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH) {
        *(size_t *)value = fake_pool_reserved_high;
        return CUDA_SUCCESS;
    }
    return CUDA_ERROR_INVALID_VALUE;
}

static CUresult stub_stream_get_capture_info_v2(
    CUstream stream, CUstreamCaptureStatus *status_out, cuuint64_t *id_out,
    CUgraph *graph_out, const CUgraphNode **deps_out, size_t *num_deps_out) {
    (void)stream;
    if (fake_capturing) {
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

static CUresult stub_ctx_set_limit(CUlimit limit, size_t value) {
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
    *value = limit == CU_LIMIT_STACK_SIZE ? fake_stack_limit : 0;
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

/* Raising the stack limit is charged to the context as context memory,
 * lowering it refunds, a change over quota is undone, a change that cannot be
 * measured never fails the call, is not charged and keeps earlier charges, and
 * destroying the context refunds the rest. The quota is 512 MiB. */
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
    REQUIRE(get_gpu_memory_usage(TEST_DEV) == 128 * MIB);
    fake_nvml_used -= 200 * MIB;
    fake_pool_reserved_high = 0;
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
