// Copyright 2026 The HAMi Authors.
/* GPU-free regression: a context from cuCtxCreate holds device memory like
 * the primary context, so it is charged while it lives. Only the primary
 * context used to be charged, so a process could create contexts that the
 * memory limit never saw. */
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <time.h>

#include "include/libcuda_hook.h"
#include "include/libvgpu.h"
#include "allocator/allocator.h"
#include "multiprocess/multiprocess_memory_limit.h"

cuda_entry_t cuda_library_entry[CUDA_ENTRY_END];
size_t context_size = 4096;
int ctx_activate[CUDA_DEVICE_MAX_COUNT];
static long charged;
static long charged_dev[2];
static int failures;
static int next_ctx = 1;
static size_t lazy_size;
static CUresult create_result = CUDA_SUCCESS;
static CUresult destroy_result = CUDA_SUCCESS;
static CUresult detach_result = CUDA_SUCCESS;
static CUcontext current_ctx;

#define EXPECT(x) do { \
    if (!(x)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); \
        failures++; \
    } \
} while (0)

void ensure_hostpid(void) {}
int driver_admission_enabled(void) { return 0; }
int driver_admission_acquire(hostpid_driver_admission_operation_t operation) {
    (void)operation;
    return -1;
}
void driver_admission_release(int *lease_fd) { *lease_fd = -1; }
void driver_admission_cleanup(void *lease_fd) { driver_admission_release(lease_fd); }
/* When set, the lazy size is what NVML would report: lazy_size for each
 * context alive at the sample. */
static int size_by_live;
static int live_created;

void size_primary_context_lazily(int cudadev) {
    (void)cudadev;
    if (context_size == 0)
        context_size = lazy_size * (size_by_live ? (size_t)live_created : 1);
}

/* The driver's context ID for each handle; a new context gets a new one,
 * also when it reuses a handle. */
#define MAX_HANDLES 64
static cuuint64_t handle_id[MAX_HANDLES];
static cuuint64_t last_id;

cuuint64_t graph_context_id(CUcontext ctx) {
    uintptr_t h = (uintptr_t)ctx;
    return h < MAX_HANDLES ? handle_id[h] : 0;
}
void graph_context_prepare_destroy(CUcontext ctx, cuuint64_t id) { (void)ctx; (void)id; }
void graph_context_destroyed(CUcontext ctx, cuuint64_t id) { (void)ctx; (void)id; }
void graph_primary_context(CUdevice dev, CUcontext ctx) { (void)dev; (void)ctx; }
void graph_primary_context_prepare_release(CUdevice dev) { (void)dev; }
void graph_primary_context_released(CUdevice dev, int reset) { (void)dev; (void)reset; }
void module_primary_context(CUdevice dev, CUcontext ctx) { (void)dev; (void)ctx; }
void module_primary_context_released(CUdevice dev, int reset) { (void)dev; (void)reset; }
void module_context_destroyed(CUcontext ctx, cuuint64_t id) { (void)ctx; (void)id; }
void module_context_created(CUcontext ctx, CUdevice dev) { (void)ctx; (void)dev; }
/* Eager library placement in new contexts is the allocator's (not linked). */
int module_context_reserve(CUdevice dev, void **records) {
    (void)dev;
    *records = NULL;
    return 1;
}
void module_context_unreserve(void *records) { (void)records; }
/* No eager loading here, so contexts never wait for module loads. */
int module_eager_loading(void) { return 0; }
void module_load_lock(void) {}
void module_load_unlock(void) {}
void module_context_placed(CUcontext ctx, cuuint64_t id, CUdevice dev, void *records) {
    (void)ctx; (void)id; (void)dev; (void)records;
}
void module_teardown_begin(void) {}
void module_teardown_end(void) {}
void array_primary_context(CUdevice dev, CUcontext ctx) { (void)dev; (void)ctx; }
void array_primary_context_released(CUdevice dev, int reset) { (void)dev; (void)reset; }
void array_context_destroyed(CUcontext ctx, cuuint64_t id) { (void)ctx; (void)id; }
void chunk_primary_context(CUdevice dev, CUcontext ctx) { (void)dev; (void)ctx; }
void chunk_primary_context_released(CUdevice dev, int reset) { (void)dev; (void)reset; }
void chunk_context_destroyed(CUcontext ctx, cuuint64_t id) { (void)ctx; (void)id; }
/* Depth of the memory-op gate, and whether creation and charging ran
 * outside it. */
static int memory_op_depth;
static int outside_gate;
/* How many of the next usage adds or removes miss the process slot. */
static int add_misses;
static int rm_misses;

/* When set, the next wait at the memory-op gate is cancelled, as a
 * pthread_cancel arriving while the gate waits for a memory sample would. */
static int cancel_at_gate;

void memory_op_enter(void) {
    if (cancel_at_gate) {
        cancel_at_gate = 0;
        pthread_cancel(pthread_self());
        pthread_testcancel();
    }
    __atomic_add_fetch(&memory_op_depth, 1, __ATOMIC_SEQ_CST);
}
void memory_op_leave(void) { __atomic_sub_fetch(&memory_op_depth, 1, __ATOMIC_SEQ_CST); }
static CUcontext synced, native_target;
static CUresult sync_result;
static _Thread_local CUcontext thread_context;

static CUresult driver_current(CUcontext *ctx) {
    *ctx = thread_context;
    return CUDA_SUCCESS;
}
static CUresult driver_sync(CUcontext ctx) {
    native_target = ctx;
    return sync_result;
}
static CUresult driver_legacy_sync(void) { return driver_sync(NULL); }

uint64_t graph_sync_begin(void) { return 42; }
void graph_synchronized(CUcontext ctx, CUstream stream, int whole_context,
                        uint64_t submitted) {
    EXPECT(memory_op_depth == 1 && !stream && whole_context && submitted == 42);
    synced = ctx;
}
void async_pool_limit_synced(void) {}
int add_gpu_device_memory_usage(int32_t pid, int dev, size_t usage, int type) {
    (void)pid; (void)type;
    if (memory_op_depth == 0) outside_gate = 1;
    if (add_misses > 0) {
        add_misses--;
        return -1;
    }
    __atomic_add_fetch(&charged, (long)usage, __ATOMIC_SEQ_CST);
    if (dev >= 0 && dev < 2) __atomic_add_fetch(&charged_dev[dev], (long)usage, __ATOMIC_SEQ_CST);
    return 0;
}
int rm_gpu_device_memory_usage(int32_t pid, int dev, size_t usage, int type) {
    (void)pid; (void)type;
    if (rm_misses > 0) {
        rm_misses--;
        return -1;
    }
    __atomic_sub_fetch(&charged, (long)usage, __ATOMIC_SEQ_CST);
    if (dev >= 0 && dev < 2) __atomic_sub_fetch(&charged_dev[dev], (long)usage, __ATOMIC_SEQ_CST);
    return 0;
}

/* With pair_wait set, a driver call waits (up to 300 ms) for a second call
 * to reach the driver too, as two threads calling at the same time would.
 * A hook that serializes the calls makes the first one time out alone. */
static pthread_mutex_t pair_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t pair_cond = PTHREAD_COND_INITIALIZER;
static int pair_wait;
static int pair_arrived;

static void wait_for_pair(void) {
    struct timespec deadline;
    if (!pair_wait) return;
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_nsec += 300 * 1000 * 1000;
    if (deadline.tv_nsec >= 1000000000L) {
        deadline.tv_sec++;
        deadline.tv_nsec -= 1000000000L;
    }
    pthread_mutex_lock(&pair_mutex);
    pair_arrived++;
    pthread_cond_broadcast(&pair_cond);
    while (pair_arrived < 2) {
        if (pthread_cond_timedwait(&pair_cond, &pair_mutex, &deadline) == ETIMEDOUT) break;
    }
    pthread_mutex_unlock(&pair_mutex);
}

/* A handle the next create returns again (0: a new one), as the driver may
 * reuse the handle of a destroyed context. */
static uintptr_t reuse_handle;

static CUresult driver_create_v2(CUcontext *ctx, unsigned int flags, CUdevice dev) {
    (void)flags; (void)dev;
    if (memory_op_depth == 0) outside_gate = 1;
    if (create_result != CUDA_SUCCESS) return create_result;
    uintptr_t h = reuse_handle != 0 ? reuse_handle
                                    : (uintptr_t)__atomic_fetch_add(&next_ctx, 1, __ATOMIC_SEQ_CST);
    reuse_handle = 0;
    if (h < MAX_HANDLES) handle_id[h] = __atomic_add_fetch(&last_id, 1, __ATOMIC_SEQ_CST);
    __atomic_add_fetch(&live_created, 1, __ATOMIC_SEQ_CST);
    *ctx = (CUcontext)h;
    wait_for_pair();
    return CUDA_SUCCESS;
}
static CUresult driver_create_v3(CUcontext *ctx, CUexecAffinityParam *params,
                                 int count, unsigned int flags, CUdevice dev) {
    (void)params; (void)count;
    return driver_create_v2(ctx, flags, dev);
}
static CUresult driver_create_v4(CUcontext *ctx, CUctxCreateParams *params,
                                 unsigned int flags, CUdevice dev) {
    (void)params;
    return driver_create_v2(ctx, flags, dev);
}
/* With this set, while destroying a context the driver hands its handle to
 * a new context on GPU 1, created by another thread before this destroy's
 * cleanup runs. */
static int create_on_destroy;
static CUcontext created_during_destroy;

static CUresult driver_destroy(CUcontext ctx) {
    if (destroy_result != CUDA_SUCCESS) return destroy_result;
    __atomic_sub_fetch(&live_created, 1, __ATOMIC_SEQ_CST);
    if (create_on_destroy) {
        create_on_destroy = 0;
        reuse_handle = (uintptr_t)ctx;
        if (cuCtxCreate_v2(&created_during_destroy, 0, 1) != CUDA_SUCCESS) return CUDA_ERROR_UNKNOWN;
    }
    return CUDA_SUCCESS;
}
static CUresult driver_attach(CUcontext *ctx, unsigned int flags) {
    (void)flags;
    *ctx = current_ctx;
    return CUDA_SUCCESS;
}
static CUresult driver_detach(CUcontext ctx) {
    (void)ctx;
    wait_for_pair();
    return detach_result;
}

static CUresult driver_get_id(CUcontext ctx, unsigned long long *id) {
    *id = graph_context_id(ctx);
    return CUDA_SUCCESS;
}

static void *detach_thread(void *arg) {
    return (void *)(uintptr_t)cuCtxDetach((CUcontext)arg);
}

static void *cancelled_create_thread(void *arg) {
    cancel_at_gate = 1;
    return (void *)(uintptr_t)cuCtxCreate_v2((CUcontext *)arg, 0, 0);
}

static void *create_thread(void *arg) {
    CUcontext *out = arg;
    return (void *)(uintptr_t)cuCtxCreate_v2(out, 0, 0);
}

static void *sync_worker(void *arg) {
    CUcontext target = arg;
    EXPECT(thread_context == NULL);
    EXPECT(cuCtxSynchronize_v2(target) == CUDA_SUCCESS);
    EXPECT(native_target == target && synced == target);
    /* Context A is current, but the caller explicitly synchronizes B. */
    CUcontext current = (CUcontext)&thread_context;
    thread_context = current;
    EXPECT(current != target);
    native_target = synced = NULL;
    EXPECT(cuCtxSynchronize_v2(target) == CUDA_SUCCESS);
    EXPECT(native_target == target && synced == target);
    EXPECT(thread_context == current && memory_op_depth == 0);
    synced = NULL;
    EXPECT(cuCtxSynchronize_v2(NULL) == CUDA_SUCCESS);
    EXPECT(native_target == NULL && synced == thread_context);
    synced = NULL;
    EXPECT(cuCtxSynchronize() == CUDA_SUCCESS && synced == thread_context);
    synced = NULL;
    sync_result = CUDA_ERROR_INVALID_CONTEXT;
    EXPECT(cuCtxSynchronize_v2(target) == CUDA_ERROR_INVALID_CONTEXT);
    EXPECT(synced == NULL && memory_op_depth == 0);
    return NULL;
}

/* The old cuCtxDestroy export, which cuda.h maps to _v2. Like the real
 * driver's, it refuses a context that is not current to the caller. */
#undef cuCtxDestroy
CUresult cuCtxDestroy(CUcontext ctx);
static int old_destroys, old_destroy_refuses;
static CUresult driver_old_destroy(CUcontext ctx) {
    old_destroys++;
    return old_destroy_refuses ? CUDA_ERROR_INVALID_CONTEXT : driver_destroy(ctx);
}

int main(void) {
    CUcontext a, b, c, d;

    log_utils_init();
    cuda_library_entry[OVERRIDE_cuCtxGetCurrent].fn_ptr = driver_current;
    cuda_library_entry[OVERRIDE_cuCtxSynchronize].fn_ptr = driver_legacy_sync;
    EXPECT(cuCtxSynchronize_v2(NULL) == CUDA_ERROR_NOT_SUPPORTED);
    cuda_library_entry[OVERRIDE_cuCtxSynchronize_v2].fn_ptr = driver_sync;
    pthread_t worker;
    if (pthread_create(&worker, NULL, sync_worker, &a) != 0) return 1;
    if (pthread_join(worker, NULL) != 0) return 1;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxCreate_v2)].fn_ptr = driver_create_v2;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxCreate_v3)].fn_ptr = driver_create_v3;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxCreate_v4)].fn_ptr = driver_create_v4;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxDestroy_v2)].fn_ptr = driver_destroy;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxAttach)].fn_ptr = driver_attach;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxDetach)].fn_ptr = driver_detach;

    /* every created context is charged, whichever version made it */
    EXPECT(cuCtxCreate_v2(&a, 0, 0) == CUDA_SUCCESS);
    EXPECT(charged == 4096);
    EXPECT(cuCtxCreate_v3(&b, NULL, 0, 0, 0) == CUDA_SUCCESS);
    EXPECT(cuCtxCreate_v4(&c, NULL, 0, 0) == CUDA_SUCCESS);
    EXPECT(charged == 3 * 4096);

    /* destroying one refunds only that one, and only once */
    EXPECT(cuCtxDestroy_v2(b) == CUDA_SUCCESS);
    EXPECT(charged == 2 * 4096);
    EXPECT(cuCtxDestroy_v2(b) == CUDA_SUCCESS);
    EXPECT(charged == 2 * 4096);

    /* a failed destroy keeps the charge */
    destroy_result = CUDA_ERROR_INVALID_CONTEXT;
    EXPECT(cuCtxDestroy_v2(a) == CUDA_ERROR_INVALID_CONTEXT);
    EXPECT(charged == 2 * 4096);
    destroy_result = CUDA_SUCCESS;
    EXPECT(cuCtxDestroy_v2(a) == CUDA_SUCCESS);
    EXPECT(cuCtxDestroy_v2(c) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    /* the old export goes to the driver's old entry and refunds the same way */
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxDestroy)].fn_ptr = driver_old_destroy;
    EXPECT(cuCtxCreate_v2(&a, 0, 0) == CUDA_SUCCESS);
    EXPECT(charged == 4096);
    old_destroy_refuses = 1;
    EXPECT(cuCtxDestroy(a) == CUDA_ERROR_INVALID_CONTEXT);
    EXPECT(charged == 4096);
    old_destroy_refuses = 0;
    EXPECT(cuCtxDestroy(a) == CUDA_SUCCESS);
    EXPECT(charged == 0);
    EXPECT(old_destroys == 2);

    /* a failed create charges nothing */
    create_result = CUDA_ERROR_OUT_OF_MEMORY;
    EXPECT(cuCtxCreate_v2(&d, 0, 0) == CUDA_ERROR_OUT_OF_MEMORY);
    EXPECT(charged == 0);
    create_result = CUDA_SUCCESS;

    /* with no primary context yet, the size is taken the same lazy way */
    context_size = 0;
    lazy_size = 8192;
    EXPECT(cuCtxCreate_v2(&d, 0, 0) == CUDA_SUCCESS);
    EXPECT(charged == 8192);
    EXPECT(cuCtxDestroy_v2(d) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    /* creation and its charge run inside the memory-op gate */
    EXPECT(!outside_gate);
    EXPECT(memory_op_depth == 0);

    /* a charge that misses the slot once is retried and refunded once */
    add_misses = 1;
    EXPECT(cuCtxCreate_v2(&d, 0, 0) == CUDA_SUCCESS);
    EXPECT(charged == 8192);
    EXPECT(cuCtxDestroy_v2(d) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    /* a long run of slot misses is still retried until the charge lands */
    add_misses = 100;
    EXPECT(cuCtxCreate_v2(&d, 0, 0) == CUDA_SUCCESS);
    EXPECT(charged == 8192);
    EXPECT(cuCtxDestroy_v2(d) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    /* a charge that never lands is not refunded later */
    add_misses = 1000000;
    EXPECT(cuCtxCreate_v2(&d, 0, 0) == CUDA_SUCCESS);
    EXPECT(charged == 0);
    add_misses = 0;
    EXPECT(cuCtxDestroy_v2(d) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    /* a refund that misses the slot once is retried */
    EXPECT(cuCtxCreate_v2(&d, 0, 0) == CUDA_SUCCESS);
    rm_misses = 1;
    EXPECT(cuCtxDestroy_v2(d) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    /* a refund that keeps missing is kept and retried by the next call */
    EXPECT(cuCtxCreate_v2(&d, 0, 0) == CUDA_SUCCESS);
    rm_misses = 1000000;
    EXPECT(cuCtxDestroy_v2(d) == CUDA_SUCCESS);
    EXPECT(charged == 8192);
    rm_misses = 0;
    EXPECT(cuCtxCreate_v2(&d, 0, 0) == CUDA_SUCCESS);
    EXPECT(charged == 8192);   /* old refund done, new context charged */
    EXPECT(cuCtxDestroy_v2(d) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    /* cuCtxDetach dropping the last reference frees the context like
     * cuCtxDestroy, so it refunds the charge, once */
    for (int i = 0; i < 3; i++) {
        EXPECT(cuCtxCreate_v4(&d, NULL, 0, 0) == CUDA_SUCCESS);
        EXPECT(charged == 8192);
        EXPECT(cuCtxDetach(d) == CUDA_SUCCESS);
        EXPECT(charged == 0);
    }
    EXPECT(cuCtxDestroy_v2(d) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    /* each cuCtxAttach adds a reference, so only the last detach refunds */
    EXPECT(cuCtxCreate_v2(&d, 0, 0) == CUDA_SUCCESS);
    current_ctx = d;
    EXPECT(cuCtxAttach(&a, 0) == CUDA_SUCCESS);
    EXPECT(cuCtxAttach(&a, 0) == CUDA_SUCCESS);
    EXPECT(cuCtxDetach(d) == CUDA_SUCCESS);
    EXPECT(cuCtxDetach(d) == CUDA_SUCCESS);
    EXPECT(charged == 8192);
    EXPECT(cuCtxDetach(d) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    /* a failed detach keeps the charge and the reference */
    EXPECT(cuCtxCreate_v2(&d, 0, 0) == CUDA_SUCCESS);
    detach_result = CUDA_ERROR_INVALID_CONTEXT;
    EXPECT(cuCtxDetach(d) == CUDA_ERROR_INVALID_CONTEXT);
    EXPECT(charged == 8192);
    detach_result = CUDA_SUCCESS;
    EXPECT(cuCtxDetach(d) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    /* destroying an attached context refunds it whatever its count */
    EXPECT(cuCtxCreate_v2(&d, 0, 0) == CUDA_SUCCESS);
    current_ctx = d;
    EXPECT(cuCtxAttach(&a, 0) == CUDA_SUCCESS);
    EXPECT(cuCtxDestroy_v2(d) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    /* detaching a context this hook did not create changes nothing */
    EXPECT(cuCtxCreate_v2(&d, 0, 0) == CUDA_SUCCESS);
    EXPECT(cuCtxDetach((CUcontext)(uintptr_t)0x7777) == CUDA_SUCCESS);
    EXPECT(charged == 8192);
    EXPECT(cuCtxDestroy_v2(d) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    /* a context created while its size is unknown is charged by the first
     * sizing that works, and refunded once */
    context_size = 0;
    lazy_size = 0;
    EXPECT(cuCtxCreate_v2(&a, 0, 0) == CUDA_SUCCESS);
    EXPECT(charged == 0);
    lazy_size = 8192;
    EXPECT(cuCtxCreate_v2(&b, 0, 0) == CUDA_SUCCESS);
    EXPECT(charged == 2 * 8192);
    EXPECT(cuCtxDestroy_v2(a) == CUDA_SUCCESS);
    EXPECT(charged == 8192);
    EXPECT(cuCtxDestroy_v2(b) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    /* one destroyed before any sizing works was never charged, so its
     * destroy refunds nothing */
    context_size = 0;
    lazy_size = 0;
    EXPECT(cuCtxCreate_v2(&a, 0, 0) == CUDA_SUCCESS);
    EXPECT(cuCtxDestroy_v2(a) == CUDA_SUCCESS);
    lazy_size = 8192;
    EXPECT(cuCtxCreate_v2(&b, 0, 0) == CUDA_SUCCESS);
    EXPECT(charged == 8192);
    EXPECT(cuCtxDestroy_v2(b) == CUDA_SUCCESS);
    EXPECT(charged == 0);

    /* a create cancelled at the memory-op gate releases its locks and its
     * record, and charges nothing */
    {
        pthread_t t;
        void *r;
        CUcontext unused = NULL;
        pthread_create(&t, NULL, cancelled_create_thread, &unused);
        pthread_join(t, &r);
        EXPECT(r == PTHREAD_CANCELED);
        EXPECT(memory_op_depth == 0);
        EXPECT(charged == 0);
        EXPECT(cuCtxCreate_v2(&d, 0, 0) == CUDA_SUCCESS);
        EXPECT(charged == 8192);
        EXPECT(cuCtxDestroy_v2(d) == CUDA_SUCCESS);
        EXPECT(charged == 0);
    }

    /* The races below need a driver with context IDs, as no legacy lock
     * then serializes these calls. */
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxGetId)].fn_ptr = driver_get_id;

    /* two concurrent detaches of a context with two references: exactly one
     * is the last, so the charge is refunded once */
    EXPECT(cuCtxCreate_v2(&d, 0, 0) == CUDA_SUCCESS);
    current_ctx = d;
    EXPECT(cuCtxAttach(&a, 0) == CUDA_SUCCESS);
    EXPECT(charged == 8192);
    {
        pthread_t t1, t2;
        void *r1, *r2;
        pair_arrived = 0;
        pair_wait = 1;
        pthread_create(&t1, NULL, detach_thread, d);
        pthread_create(&t2, NULL, detach_thread, d);
        pthread_join(t1, &r1);
        pthread_join(t2, &r2);
        pair_wait = 0;
        EXPECT((uintptr_t)r1 == CUDA_SUCCESS && (uintptr_t)r2 == CUDA_SUCCESS);
    }
    EXPECT(charged == 0);

    /* two concurrent first creates: the lazy size is sampled with only one
     * context alive, so each context is charged its own size once */
    context_size = 0;
    live_created = 0;
    size_by_live = 1;
    {
        pthread_t t1, t2;
        CUcontext c1 = NULL, c2 = NULL;
        pair_arrived = 0;
        pair_wait = 1;
        pthread_create(&t1, NULL, create_thread, &c1);
        pthread_create(&t2, NULL, create_thread, &c2);
        pthread_join(t1, NULL);
        pthread_join(t2, NULL);
        pair_wait = 0;
        EXPECT(context_size == 8192);
        EXPECT(charged == 2 * 8192);
        EXPECT(cuCtxDestroy_v2(c1) == CUDA_SUCCESS);
        EXPECT(cuCtxDestroy_v2(c2) == CUDA_SUCCESS);
        EXPECT(charged == 0);
    }
    size_by_live = 0;

    /* a context on GPU 0 is destroyed and its handle reused on GPU 1 before
     * the destroy's cleanup runs: the cleanup refunds only GPU 0 */
    EXPECT(cuCtxCreate_v2(&d, 0, 0) == CUDA_SUCCESS);
    EXPECT(charged_dev[0] == 8192 && charged_dev[1] == 0);
    create_on_destroy = 1;
    EXPECT(cuCtxDestroy_v2(d) == CUDA_SUCCESS);
    EXPECT(created_during_destroy == d);
    EXPECT(charged_dev[0] == 0);
    EXPECT(charged_dev[1] == 8192);
    EXPECT(cuCtxDestroy_v2(created_during_destroy) == CUDA_SUCCESS);
    EXPECT(charged_dev[0] == 0 && charged_dev[1] == 0);

    /* a driver without cuCtxCreate_v3 or _v4 reports NOT_SUPPORTED and
     * charges nothing */
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxCreate_v3)].fn_ptr = NULL;
    cuda_library_entry[CUDA_OVERRIDE_ENUM(cuCtxCreate_v4)].fn_ptr = NULL;
    EXPECT(cuCtxCreate_v3(&d, NULL, 0, 0, 0) == CUDA_ERROR_NOT_SUPPORTED);
    EXPECT(cuCtxCreate_v4(&d, NULL, 0, 0) == CUDA_ERROR_NOT_SUPPORTED);
    EXPECT(charged_dev[0] == 0 && charged_dev[1] == 0);

    if (failures) return 1;
    puts("created context charge tests passed");
    return 0;
}
