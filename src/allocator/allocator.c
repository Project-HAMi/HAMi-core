#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <unistd.h>

#include "allocator.h"
#include "include/log_utils.h"
#include "include/libcuda_hook.h"
#include "multiprocess/multiprocess_memory_limit.h"


allocated_list *device_overallocated;
allocated_list *device_allocasync;

extern CUresult
    cuMemoryAllocate(CUdeviceptr* dptr, size_t bytesize, void* data);
extern CUresult cuMemoryFree(CUdeviceptr dptr);

pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;

static void graph_reclaim(unsigned int trim_mask);
static unsigned int graph_trim_mask(int dev, size_t addon);
static int async_pool_reclaim(int dev);

/* already_locked: caller already holds lock_shrreg (not reentrant). */
static int oom_check_impl(const int dev, size_t addon, int already_locked) {
    CUdevice d;
    if (dev == -1) {
        if (cuCtxGetDevice(&d) != CUDA_SUCCESS) {
            LOG_WARN("oom_check: no current context, skipping enforcement");
            return 0;
        }
    } else {
        d=dev;
    }
    uint64_t limit = get_current_device_memory_limit(d);
    /* limit[] is CUDA indexed, used[] is NVML indexed. */
    size_t _usage = get_gpu_memory_usage(cuda_to_nvml_map(d));

    if (limit == 0) {
        return 0;
    }

    /* An addon this large would wrap the sum and slip under the limit. */
    size_t new_allocated = addon > SIZE_MAX - _usage ? SIZE_MAX : _usage + addon;
    LOG_INFO("_usage=%lu limit=%lu new_allocated=%lu",_usage,limit,new_allocated);
    if (new_allocated > limit) {
        int cleared;

        if (already_locked) {
            cleared = clear_proc_slot_nolock(1);
        } else {
            lock_shrreg();
            cleared = clear_proc_slot_nolock(1);
            unlock_shrreg();
        }
        if (cleared > 0)
            return oom_check_impl(dev, addon, already_locked);
        return 1;
    }
    return 0;
}

/** Retry a refused quota check after releasing unused graph backing. */
int oom_check(const int dev, size_t addon) {
    graph_reclaim(0);
    int ret = oom_check_impl(dev, addon, 0);
    if (ret && async_pool_reclaim(dev)) {
        ret = oom_check_impl(dev, addon, 0);
    }
    if (ret) {
        unsigned int trim_mask = graph_trim_mask(dev, addon);
        if (trim_mask != 0) graph_reclaim(trim_mask);
        ret = oom_check_impl(dev, addon, 0);
    }
    if (ret) count_memory_refusal(dev);
    return ret;
}

/** Reserve device quota atomically under the shared lock. */
static int reserve_device_memory_impl(CUdevice dev, size_t size) {
    lock_shrreg();
    if (oom_check_impl(dev, size, 1)) {
        unlock_shrreg();
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    add_gpu_device_memory_usage(getpid(), dev, size, 2);
    unlock_shrreg();
    return 0;
}

/** Refresh graph backing before atomically reserving ordinary device quota. */
/* Set by the Vulkan layer: releases charges that are no longer held (an
 * exported fd the application has closed), so a reservation can succeed
 * without another Vulkan call in this process. */
static void (*g_reclaim_hook)(void) = NULL;

void allocator_set_reclaim_hook(void (*hook)(void)) {
    __atomic_store_n(&g_reclaim_hook, hook, __ATOMIC_RELEASE);
}

static int reserve_device_memory_try(CUdevice dev, size_t size) {
    graph_reclaim(0);
    int ret = reserve_device_memory_impl(dev, size);
    void (*hook)(void) = __atomic_load_n(&g_reclaim_hook, __ATOMIC_ACQUIRE);
    if (ret != CUDA_SUCCESS && hook) {
        hook();
        ret = reserve_device_memory_impl(dev, size);
    }
    if (ret != CUDA_SUCCESS && async_pool_reclaim(dev)) {
        ret = reserve_device_memory_impl(dev, size);
    }
    if (ret != CUDA_SUCCESS) {
        unsigned int trim_mask = graph_trim_mask(dev, size);
        if (trim_mask != 0) graph_reclaim(trim_mask);
        ret = reserve_device_memory_impl(dev, size);
    }
    return ret;
}

int reserve_device_memory(CUdevice dev, size_t size) {
    int ret = reserve_device_memory_try(dev, size);
    if (ret != CUDA_SUCCESS) count_memory_refusal(dev);
    return ret;
}

void release_device_memory(CUdevice dev, size_t size) {
    lock_shrreg();
    rm_gpu_device_memory_usage(getpid(), dev, size, 2);
    unlock_shrreg();
}

static CUresult reserve_typed_memory_impl(CUdevice dev, size_t size, int type) {
    lock_shrreg();
    if (oom_check_impl(dev, size, 1)) {
        unlock_shrreg();
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    add_gpu_device_memory_usage(getpid(), dev, size, type);
    unlock_shrreg();
    return CUDA_SUCCESS;
}

static CUresult reserve_typed_memory(CUdevice dev, size_t size, int type) {
    graph_reclaim(0);
    CUresult ret = reserve_typed_memory_impl(dev, size, type);
    if (ret != CUDA_SUCCESS && async_pool_reclaim(dev)) {
        ret = reserve_typed_memory_impl(dev, size, type);
    }
    if (ret != CUDA_SUCCESS) {
        unsigned int trim_mask = graph_trim_mask(dev, size);
        if (trim_mask != 0) graph_reclaim(trim_mask);
        ret = reserve_typed_memory_impl(dev, size, type);
    }
    return ret;
}

static void release_typed_memory(CUdevice dev, size_t size, int type) {
    lock_shrreg();
    rm_gpu_device_memory_usage(getpid(), dev, size, type);
    unlock_shrreg();
}

CUresult reserve_module_memory(CUdevice dev, size_t size) {
    CUresult ret = reserve_typed_memory(dev, size, 1);
    if (ret != CUDA_SUCCESS) count_memory_refusal(dev);
    return ret;
}

void release_module_memory(CUdevice dev, size_t size) {
    release_typed_memory(dev, size, 1);
}

static pthread_mutex_t mem_op_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t mem_op_cond = PTHREAD_COND_INITIALIZER;
static pthread_once_t mem_op_atfork_once = PTHREAD_ONCE_INIT;
static int mem_op_inflight = 0;
static int mem_op_sampling = 0;
/*
 * A cancel inside a counted gate or under graph_mutex, for example in the
 * sem_timedwait of lock_shrreg, skips the leave and keeps the count up or
 * the mutex held for good.  These regions share one per-thread depth, so the
 * caller's cancel state comes back on the last exit in any nesting.
 */
static _Thread_local int no_cancel_depth = 0;
static _Thread_local int no_cancel_saved = PTHREAD_CANCEL_ENABLE;
static _Thread_local int mem_op_depth = 0;
static _Thread_local int mod_graph_depth = 0;

static void no_cancel_enter(void) {
    if (no_cancel_depth++ == 0) {
        pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &no_cancel_saved);
    }
}

static void no_cancel_leave(void) {
    if (no_cancel_depth > 0 && --no_cancel_depth == 0) {
        pthread_setcancelstate(no_cancel_saved, NULL);
    }
}

void allocator_no_cancel_enter(void) {
    no_cancel_enter();
}

void allocator_no_cancel_leave(void) {
    no_cancel_leave();
}

static pthread_mutex_t mod_graph_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t mod_graph_cond = PTHREAD_COND_INITIALIZER;
static int mod_graph_inflight = 0;
static int mod_graph_quiesced = 0;
/* Loads whose samples leave pool memory out: only calls that can place or
 * free memory in no pool wait for them (module_graph_enter_whole_load). */
static int mod_graph_loads_open = 0;
/* The open load is a graph build or destroy (set under module_load_lock).
 * Graph launches and it don't wait for each other: a launch can block in the
 * driver for as long as its queue is full, and it places pool memory. */
static int mod_graph_build = 0;
static int mod_graph_launches = 0;
static int mod_graph_launched = 0;  /* one was in the driver since module_graph_build */
static _Thread_local int mod_graph_launching = 0;
/* A device reached POOL_SNAPSHOT_MAX pools: pool calls wait for open loads. */
static int mod_graph_pools_unread = 0;

static void reset_memory_ops_after_fork(void) {
    mem_op_mutex = (pthread_mutex_t)PTHREAD_MUTEX_INITIALIZER;
    mem_op_cond = (pthread_cond_t)PTHREAD_COND_INITIALIZER;
    mem_op_inflight = 0;
    mem_op_sampling = 0;
    mod_graph_mutex = (pthread_mutex_t)PTHREAD_MUTEX_INITIALIZER;
    mod_graph_cond = (pthread_cond_t)PTHREAD_COND_INITIALIZER;
    mod_graph_inflight = 0;
    mod_graph_quiesced = 0;
    mod_graph_loads_open = 0;
    mod_graph_build = 0;
    mod_graph_launches = 0;
    mod_graph_pools_unread = 0;
}

static void register_memory_ops_atfork(void) {
    pthread_atfork(NULL, NULL, reset_memory_ops_after_fork);
}

static void unlock_gate_mutex_cleanup(void *arg) {
    pthread_mutex_unlock((pthread_mutex_t *)arg);
}

static void cancel_memory_sampling_cleanup(void *unused) {
    (void)unused;
    mem_op_sampling--;
    if (mem_op_sampling == 0) {
        pthread_cond_broadcast(&mem_op_cond);
    }
    pthread_mutex_unlock(&mem_op_mutex);
}

static void cancel_module_graph_quiesce_cleanup(void *unused) {
    (void)unused;
    mod_graph_quiesced--;
    if (mod_graph_quiesced == 0) {
        pthread_cond_broadcast(&mod_graph_cond);
    }
    pthread_mutex_unlock(&mod_graph_mutex);
}

void memory_op_enter(void) {
    if (mem_op_depth > 0) {
        mem_op_depth++;
        return;
    }
    pthread_once(&mem_op_atfork_once, register_memory_ops_atfork);
    pthread_mutex_lock(&mem_op_mutex);
    pthread_cleanup_push(unlock_gate_mutex_cleanup, &mem_op_mutex);
    while (mem_op_sampling > 0) {
        pthread_cond_wait(&mem_op_cond, &mem_op_mutex);
    }
    /* No cancellation point between here and the count. */
    no_cancel_enter();
    mem_op_inflight++;
    mem_op_depth = 1;
    pthread_cleanup_pop(1);
}

void memory_op_leave(void) {
    if (mem_op_depth <= 0 || --mem_op_depth > 0) {
        return;
    }
    pthread_mutex_lock(&mem_op_mutex);
    if (mem_op_inflight > 0) {
        mem_op_inflight--;
    }
    if (mem_op_inflight == 0 && mem_op_sampling > 0) {
        pthread_cond_broadcast(&mem_op_cond);
    }
    pthread_mutex_unlock(&mem_op_mutex);
    no_cancel_leave();
}

void memory_sampling_enter(void) {
    pthread_once(&mem_op_atfork_once, register_memory_ops_atfork);
    pthread_mutex_lock(&mem_op_mutex);
    mem_op_sampling++;
    pthread_cleanup_push(cancel_memory_sampling_cleanup, NULL);
    while (mem_op_inflight > 0) {
        pthread_cond_wait(&mem_op_cond, &mem_op_mutex);
    }
    pthread_cleanup_pop(0);
    pthread_mutex_unlock(&mem_op_mutex);
}

void memory_sampling_leave(void) {
    pthread_mutex_lock(&mem_op_mutex);
    mem_op_sampling--;
    if (mem_op_sampling == 0) {
        pthread_cond_broadcast(&mem_op_cond);
    }
    pthread_mutex_unlock(&mem_op_mutex);
}

static void module_graph_enter_gate(int whole_load, int launch) {
    if (mod_graph_depth > 0) {
        mod_graph_depth++;
        return;
    }
    pthread_once(&mem_op_atfork_once, register_memory_ops_atfork);
    pthread_mutex_lock(&mod_graph_mutex);
    pthread_cleanup_push(unlock_gate_mutex_cleanup, &mod_graph_mutex);
    while (!(launch && mod_graph_build) &&
           (mod_graph_quiesced > 0 ||
            ((whole_load || __atomic_load_n(&mod_graph_pools_unread, __ATOMIC_RELAXED)) &&
             mod_graph_loads_open > 0))) {
        pthread_cond_wait(&mod_graph_cond, &mod_graph_mutex);
    }
    no_cancel_enter();
    mod_graph_inflight++;
    mod_graph_launches += mod_graph_launching = launch;
    mod_graph_launched |= launch;
    mod_graph_depth = 1;
    pthread_cleanup_pop(1);
}

void module_graph_enter(void) {
    module_graph_enter_gate(0, 0);
}

void module_graph_enter_whole_load(void) {
    module_graph_enter_gate(1, 0);
}

void module_graph_enter_launch(void) {
    module_graph_enter_gate(1, 1);
}

void module_graph_leave(void) {
    if (mod_graph_depth <= 0 || --mod_graph_depth > 0) {
        return;
    }
    pthread_mutex_lock(&mod_graph_mutex);
    if (mod_graph_inflight > 0) {
        mod_graph_inflight--;
    }
    mod_graph_launches -= mod_graph_launching;
    if (mod_graph_quiesced > 0) {
        pthread_cond_broadcast(&mod_graph_cond);
    }
    pthread_mutex_unlock(&mod_graph_mutex);
    no_cancel_leave();
}

void module_graph_quiesce_enter(void) {
    pthread_once(&mem_op_atfork_once, register_memory_ops_atfork);
    pthread_mutex_lock(&mod_graph_mutex);
    mod_graph_quiesced++;
    pthread_cleanup_push(cancel_module_graph_quiesce_cleanup, NULL);
    while (mod_graph_inflight - (mod_graph_build ? mod_graph_launches : 0) > 0) {
        pthread_cond_wait(&mod_graph_cond, &mod_graph_mutex);
    }
    pthread_cleanup_pop(0);
    pthread_mutex_unlock(&mod_graph_mutex);
}

void module_graph_quiesce_leave(void) {
    pthread_mutex_lock(&mod_graph_mutex);
    mod_graph_quiesced--;
    if (mod_graph_quiesced == 0) {
        pthread_cond_broadcast(&mod_graph_cond);
    }
    pthread_mutex_unlock(&mod_graph_mutex);
}

int module_graph_build(int on) {
    pthread_mutex_lock(&mod_graph_mutex);
    int launched = mod_graph_launched;
    mod_graph_build = on;
    mod_graph_launched = mod_graph_launches > 0;
    pthread_mutex_unlock(&mod_graph_mutex);
    return launched;
}

void module_graph_load_open(int open) {
    pthread_mutex_lock(&mod_graph_mutex);
    mod_graph_loads_open += open ? 1 : -1;
    if (mod_graph_loads_open == 0) {
        pthread_cond_broadcast(&mod_graph_cond);
    }
    pthread_mutex_unlock(&mod_graph_mutex);
}

void allocator_init() {
    LOG_DEBUG("Allocator_init\n");

    device_overallocated = malloc(sizeof(allocated_list));
    if (!device_overallocated) {
        LOG_ERROR("allocator_init: malloc failed");
        exit(EXIT_FAILURE);
    }
    LIST_INIT(device_overallocated);
    device_allocasync = malloc(sizeof(allocated_list));
    if (!device_allocasync) {
        LOG_ERROR("allocator_init: malloc failed");
        exit(EXIT_FAILURE);
    }
    LIST_INIT(device_allocasync);

    pthread_mutex_init(&mutex,NULL);
}

/* Wrap INIT_ALLOCATED_LIST_ENTRY so QUIT_WITH_ERROR returns here, not from
 * callers that hold mutex / CUDA memory / shared reservations. */
static int new_allocated_list_entry(allocated_list_entry **out,
                                    CUdeviceptr address, size_t size,
                                    CUdevice dev) {
    allocated_list_entry *e;
    INIT_ALLOCATED_LIST_ENTRY(e, address, size, dev);
    *out = e;
    return 0;
}

/* Primary contexts per device, whose teardown calls carry no handle. */
static CUcontext chunk_primary_ctx[CUDA_DEVICE_MAX_COUNT];
static cuuint64_t chunk_primary_ctx_id[CUDA_DEVICE_MAX_COUNT];

/* Green contexts run in their device's primary context. Memory allocated in
 * one stays until that primary context is torn down, not until the green
 * context is destroyed, so it is owned by the primary context. */
typedef struct chunk_green_context {
    CUcontext ctx;
    cuuint64_t id;
    CUdevice dev;
    struct chunk_green_context *next;
} chunk_green_context_t;
static chunk_green_context_t *chunk_green_contexts;
static pthread_mutex_t chunk_green_mutex = PTHREAD_MUTEX_INITIALIZER;

/* The device of a live green context, or -1 for any other context. */
static CUdevice chunk_green_device(CUcontext ctx, cuuint64_t id) {
    CUdevice dev = -1;

    if (__atomic_load_n(&chunk_green_contexts, __ATOMIC_ACQUIRE) == NULL) {
        return -1;
    }
    pthread_mutex_lock(&chunk_green_mutex);
    for (chunk_green_context_t *g = chunk_green_contexts; g != NULL; g = g->next) {
        if (g->ctx == ctx && g->id == id) {
            dev = g->dev;
            break;
        }
    }
    pthread_mutex_unlock(&chunk_green_mutex);
    return dev;
}

/* Replaces a live green context by its device's primary context, which owns
 * the memory allocated in it. Other contexts own their memory themselves. */
void memory_owner_context(CUcontext *ctx, cuuint64_t *id) {
    CUdevice dev = chunk_green_device(*ctx, *id);

    if (dev >= 0 && dev < CUDA_DEVICE_MAX_COUNT) {
        pthread_mutex_lock(&mutex);
        *ctx = chunk_primary_ctx[dev];
        *id = chunk_primary_ctx_id[dev];
        pthread_mutex_unlock(&mutex);
    }
}

/* The current context and its generation, read before taking mutex. */
static void current_chunk_owner(CUcontext *ctx, cuuint64_t *id) {
    *ctx = NULL;
    *id = 0;
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuCtxGetCurrent) == NULL ||
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetCurrent, ctx) != CUDA_SUCCESS ||
        *ctx == NULL) {
        *ctx = NULL;
        return;
    }
    *id = graph_context_id(*ctx);
    memory_owner_context(ctx, id);
}

/* Records a new green context. Returns -1 if it cannot be recorded. */
int chunk_green_context(CUcontext ctx, cuuint64_t id, CUdevice dev) {
    chunk_green_context_t *g;

    if (ctx == NULL || dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        return -1;
    }
    g = malloc(sizeof(*g));
    if (g == NULL) {
        return -1;
    }
    g->ctx = ctx;
    g->id = id;
    g->dev = dev;
    pthread_mutex_lock(&chunk_green_mutex);
    g->next = chunk_green_contexts;
    __atomic_store_n(&chunk_green_contexts, g, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&chunk_green_mutex);
    return 0;
}

/* Forgets a destroyed green context, so a reused handle is not mapped. */
void chunk_green_context_destroyed(CUcontext ctx, cuuint64_t id) {
    chunk_green_context_t **link, *gone = NULL;

    pthread_mutex_lock(&chunk_green_mutex);
    for (link = &chunk_green_contexts; *link != NULL; link = &(*link)->next) {
        if ((*link)->ctx == ctx && (*link)->id == id) {
            gone = *link;
            __atomic_store_n(link, gone->next, __ATOMIC_RELEASE);
            break;
        }
    }
    pthread_mutex_unlock(&chunk_green_mutex);
    free(gone);
}

int add_chunk(CUdeviceptr *address, size_t size) {
    CUdevice dev;
    CUresult res;
    allocated_list_entry *e;
    CUcontext owner;
    cuuint64_t owner_id;
    size_t charge = device_alloc_charge(size);

    if (cuCtxGetDevice(&dev) != CUDA_SUCCESS) {
        /* No current context on this thread (for example a worker thread that
         * never bound one). We cannot attribute or bound this allocation to a
         * device, so forward it to the driver rather than index per-device
         * state with an undefined id. */
        LOG_WARN("add_chunk: no current context, forwarding allocation without tracking");
        return cuMemoryAllocate(address, size, NULL);
    }

    /* Reserve under the shared-region lock so concurrent processes cannot
     * both pass oom_check before either commits usage. CUDA alloc stays
     * outside the lock. */
    memory_op_enter();
    if (reserve_device_memory(dev, charge) != 0) {
        memory_op_leave();
        return CUDA_ERROR_OUT_OF_MEMORY;
    }

    if (new_allocated_list_entry(&e, 0, charge, dev) != 0) {
        release_device_memory(dev, charge);
        memory_op_leave();
        return CUDA_ERROR_OUT_OF_MEMORY;
    }

    /* GPU allocation stays outside the shared-region and allocator locks. */
    res = cuMemoryAllocate(address, size, NULL);
    if (res != CUDA_SUCCESS) {
        LOG_ERROR("cuMemoryAllocate failed res=%d", res);
        free(e->entry);
        free(e);
        release_device_memory(dev, charge);
        memory_op_leave();
        return res;
    }

    current_chunk_owner(&owner, &owner_id);
    pthread_mutex_lock(&mutex);
    e->entry->address = *address;
    e->entry->ctx = owner;
    e->entry->ctx_id = owner_id;
    LIST_ADD(device_overallocated, e);
    pthread_mutex_unlock(&mutex);
    memory_op_leave();
    return 0;
}

static int add_owned_chunk(CUdeviceptr address, size_t size, CUdevice dev,
                           CUcontext owner, cuuint64_t owner_id) {
    allocated_list_entry *e;

    pthread_mutex_lock(&mutex);
    if (new_allocated_list_entry(&e, 0, size, dev) != 0) {
        pthread_mutex_unlock(&mutex);
        return -1;
    }
    e->entry->address = address;
    e->entry->ctx = owner;
    e->entry->ctx_id = owner_id;
    LIST_ADD(device_overallocated, e);
    pthread_mutex_unlock(&mutex);
    return 0;
}

/* Track a pointer in the local list. Caller must already have reserved
 * `size` via reserve_device_memory() (or equivalent usage accounting). */
int add_chunk_only(CUdeviceptr address, size_t size, CUdevice dev) {
    return add_owned_chunk(address, size, dev, NULL, 0);
}

int add_context_chunk_only(CUdeviceptr address, size_t size, CUdevice dev) {
    CUcontext owner;
    cuuint64_t owner_id;

    current_chunk_owner(&owner, &owner_id);
    return add_owned_chunk(address, size, dev, owner, owner_id);
}

/*
 * Context teardown frees the context's cuMemAlloc, cuMemAllocPitch and
 * cuMemAllocManaged memory without cuMemFree, so refund the chunks that
 * context generation owns. Called only after a successful teardown. The
 * removed entries also keep a later cuMemFree of a reused address from
 * matching them.
 */
void chunk_context_destroyed(CUcontext ctx, cuuint64_t id) {
    size_t refund[CUDA_DEVICE_MAX_COUNT] = {0};
    allocated_list_entry *cur, *next;
    int dev;

    /* Nothing is tracked before allocator_init(). */
    if (ctx == NULL || device_overallocated == NULL) {
        return;
    }
    no_cancel_enter();
    pthread_mutex_lock(&mutex);
    for (cur = device_overallocated->head; cur != NULL; cur = next) {
        next = cur->next;
        if (cur->entry->ctx == ctx && cur->entry->ctx_id == id) {
            dev = cur->entry->dev;
            if (dev >= 0 && dev < CUDA_DEVICE_MAX_COUNT) {
                refund[dev] += cur->entry->length;
            }
            LIST_REMOVE(device_overallocated, cur);
        }
    }
    pthread_mutex_unlock(&mutex);
    for (dev = 0; dev < CUDA_DEVICE_MAX_COUNT; dev++) {
        if (refund[dev] != 0) {
            release_device_memory(dev, refund[dev]);
        }
    }
    no_cancel_leave();
}

/* Remembers a device's primary context and its generation. */
void chunk_primary_context(CUdevice dev, CUcontext ctx) {
    cuuint64_t id;

    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        return;
    }
    id = graph_context_id(ctx);
    pthread_mutex_lock(&mutex);
    chunk_primary_ctx[dev] = ctx;
    chunk_primary_ctx_id[dev] = id;
    pthread_mutex_unlock(&mutex);
}

/* A final release or a reset destroys the primary context's memory. */
void chunk_primary_context_released(CUdevice dev, int reset) {
    CUcontext ctx;
    cuuint64_t id;

    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        return;
    }
    pthread_mutex_lock(&mutex);
    ctx = chunk_primary_ctx[dev];
    id = chunk_primary_ctx_id[dev];
    if (!reset) {
        chunk_primary_ctx[dev] = NULL;
        chunk_primary_ctx_id[dev] = 0;
    }
    pthread_mutex_unlock(&mutex);
    chunk_context_destroyed(ctx, id);
    if (reset && ctx != NULL) {
        /* The handle survives a reset; record its new generation. */
        chunk_primary_context(dev, ctx);
    }
}

int check_memory_type(CUdeviceptr address) {
    allocated_list_entry *cursor;
    pthread_mutex_lock(&mutex);
    for (cursor = device_overallocated->head; cursor != NULL; cursor = cursor->next) {
        if ((cursor->entry->address <= address) &&
            (cursor->entry->address + cursor->entry->length >= address)) {
            pthread_mutex_unlock(&mutex);
            return CU_MEMORYTYPE_DEVICE;
        }
    }
    pthread_mutex_unlock(&mutex);
    return CU_MEMORYTYPE_HOST;
}

static size_t async_pool_limit_release(CUdevice dev, CUmemoryPool pool, size_t size,
                                       int query);

/* Both free APIs accept both allocation kinds. Under mutex, refund the
 * original device and any pool charge only after the native free succeeds.
 * The pool may keep the freed memory, which stays charged; its attributes
 * are read only when query is set, as they cannot be read while the stream
 * is capturing. */
static void refund_chunk(allocated_list *list, allocated_list_entry *val, int query) {
    CUdevice dev = val->entry->dev;
    size_t size = val->entry->length;
    size_t refund = size;
    if (list == device_allocasync) {
        refund = async_pool_limit_release(dev, val->entry->pool, size, query);
    }
    LIST_REMOVE(list, val);
    if (refund > 0) {
        rm_gpu_device_memory_usage(getpid(), dev, refund, 2);
    }
}

int remove_chunk(allocated_list *a_list, CUdeviceptr dptr) {
    static uint64_t next_free_id;  /* Protected by mutex. Zero means unclaimed. */
    uint64_t free_id = 0;

    memory_op_enter();
    pthread_mutex_lock(&mutex);
    allocated_list_entry *val = allocated_list_find(a_list, dptr);
    if (val == NULL && device_allocasync != NULL) {
        val = allocated_list_find(device_allocasync, dptr);
        if (val != NULL) {
            /* Pool allocations survive context teardown. Serialize the native
             * free and refund so reuse cannot observe a stale pool charge. */
            CUresult ret = cuMemoryFree(dptr);
            if (ret == CUDA_SUCCESS) refund_chunk(device_allocasync, val, 1);
            pthread_mutex_unlock(&mutex);
            memory_op_leave();
            return ret;
        }
    }
    if (val != NULL) {
        free_id = ++next_free_id;
        if (free_id == 0) free_id = ++next_free_id;
        val->free_id = free_id;
    }
    pthread_mutex_unlock(&mutex);

    /* Keep the charge until CUDA succeeds. During the unlocked driver call
     * context teardown can retire this entry and CUDA can reuse its address. */
    CUresult ret = cuMemoryFree(dptr);
    if (free_id != 0) {
        pthread_mutex_lock(&mutex);
        val = allocated_list_find_by_free_id(a_list, dptr, free_id);
        if (val != NULL && ret == CUDA_SUCCESS) {
            refund_chunk(a_list, val, 1);
        } else if (val != NULL) {
            val->free_id = 0;
        }
        pthread_mutex_unlock(&mutex);
    }
    memory_op_leave();
    return ret;
}

int remove_chunk_only(CUdeviceptr dptr) {
    allocated_list *a_list = device_overallocated;
    size_t t_size;
    CUdevice t_dev;

    pthread_mutex_lock(&mutex);
    if (a_list->length == 0) {
        pthread_mutex_unlock(&mutex);
        return -1;
    }
    allocated_list_entry *val = allocated_list_find(a_list, dptr);
    if (val != NULL) {
        t_size = val->entry->length;
        t_dev = val->entry->dev;
        LIST_REMOVE(a_list, val);
        rm_gpu_device_memory_usage(getpid(), t_dev, t_size, 2);
        pthread_mutex_unlock(&mutex);
        return 0;
    }
    pthread_mutex_unlock(&mutex);
    return -1;
}

/* VMM accounting. Memory from cuMemCreate stays allocated in the driver until
 * every handle reference is released and every mapping of it is unmapped, so
 * the charge is held until both are true. */
typedef struct vmm_allocation {
    CUdevice dev;
    size_t bytes;
    int handles;  /* distinct handle entries, including pending imports */
    struct vmm_allocation *next_export;
    uint64_t tracker_id;
    int exports;  /* epoll instance for this allocation's exported POSIX fds */
} vmm_allocation;

struct vmm_handle_entry {
    CUmemGenericAllocationHandle handle;
    vmm_allocation *allocation;
    int refs;   /* create/import + retain - release */
    int nmaps;  /* live cuMemMap ranges */
    struct vmm_handle_entry *next;
};
struct vmm_map_entry {
    CUdeviceptr ptr;
    vmm_handle_entry *h;
    struct vmm_map_entry *next;
};
static vmm_allocation *vmm_exports;
static vmm_handle_entry *vmm_handles;
static vmm_map_entry *vmm_maps;
static pthread_mutex_t vmm_mutex = PTHREAD_MUTEX_INITIALIZER;

static vmm_handle_entry *vmm_find(CUmemGenericAllocationHandle handle) {
    for (vmm_handle_entry *h = vmm_handles; h != NULL; h = h->next) {
        if (h->handle == handle) return h;
    }
    return NULL;
}

/* Each tracker watches the same process-lifetime marker with a different tag.
 * fdinfo lets us identify a tracker even after all CUDA exports have closed. */
static int vmm_marker = -1;

static int vmm_is_tracker(int ep, vmm_allocation *a) {
    char path[64], line[256];
    snprintf(path, sizeof(path), "/proc/self/fdinfo/%d", ep);
    FILE *info = fopen(path, "re");
    if (info == NULL) return 0;
    int found = 0, target;
    unsigned int events;
    unsigned long long tag;
    while (fgets(line, sizeof(line), info) != NULL) {
        if (sscanf(line, "tfd: %d events: %x data: %llx", &target, &events, &tag) == 3 &&
            target == vmm_marker && tag == a->tracker_id) {
            found = 1;
            break;
        }
    }
    fclose(info);
    return found;
}

static int vmm_create_tracker(vmm_allocation *a) {
    if (vmm_marker < 0) vmm_marker = eventfd(0, EFD_CLOEXEC);
    if (vmm_marker < 0) return -1;
    int ep = epoll_create1(EPOLL_CLOEXEC);
    if (ep < 0) return -1;
    static uint64_t next_id;  /* protected by vmm_mutex */
    a->tracker_id = ++next_id;
    struct epoll_event marker = {.data.u64 = a->tracker_id};
    if (epoll_ctl(ep, EPOLL_CTL_ADD, vmm_marker, &marker) < 0) {
        int error = errno;
        close(ep);
        errno = error;
        return -1;
    }
    return ep;
}

/* Pin the open file before checking it, so a later dup2 cannot redirect ctl. */
static int vmm_tracker_ctl(vmm_allocation *a, int op, int fd, struct epoll_event *event) {
    int ep = fcntl(a->exports, F_DUPFD_CLOEXEC, 0);
    if (ep < 0) return -1;
    int ret = -1;
    if (vmm_is_tracker(ep, a)) ret = epoll_ctl(ep, op, fd, event);
    else errno = EBADF;
    int err = errno;
    close(ep);
    errno = err;
    return ret;
}

/* Handle values can be reused while another handle still owns the memory.
 * Keep the charge on the allocation, independent of the original handle. */
static void vmm_put_allocation(vmm_allocation *a) {
    if (--a->handles != 0) return;
    if (a->exports >= 0) {
        vmm_allocation **pp = &vmm_exports;
        while (*pp != a) pp = &(*pp)->next_export;
        *pp = a->next_export;
        if (vmm_is_tracker(a->exports, a)) close(a->exports);
    }
    release_device_memory(a->dev, a->bytes);
    free(a);
}

/* Call with vmm_mutex held. */
static void vmm_maybe_drop(vmm_handle_entry *h) {
    if (h->refs > 0 || h->nmaps > 0) return;
    vmm_handle_entry **pp = &vmm_handles;
    while (*pp != h) pp = &(*pp)->next;
    *pp = h->next;
    vmm_put_allocation(h->allocation);
    free(h);
}

vmm_handle_entry *vmm_create_begin(size_t bytes, CUdevice dev) {
    vmm_handle_entry *h = calloc(1, sizeof(*h));
    if (h == NULL) return NULL;
    h->allocation = malloc(sizeof(*h->allocation));
    if (h->allocation == NULL) {
        free(h);
        return NULL;
    }
    *h->allocation = (vmm_allocation){.dev = dev, .bytes = bytes, .handles = 1, .exports = -1};
    h->refs = 1;
    return h;
}

void vmm_create_end(vmm_handle_entry *pending, const CUmemGenericAllocationHandle *handle) {
    if (handle == NULL) {
        vmm_put_allocation(pending->allocation);
        free(pending);
        return;
    }
    pending->handle = *handle;
    pthread_mutex_lock(&vmm_mutex);
    pending->next = vmm_handles;
    vmm_handles = pending;
    pthread_mutex_unlock(&vmm_mutex);
}

/* An epoll registration identifies both the fd number and the open file.
 * It neither duplicates the CUDA fd nor keeps the exported memory alive.
 * A closed fd reused for an unrelated export will not match EPOLL_CTL_MOD. */
void vmm_handle_exported(CUmemGenericAllocationHandle handle, int fd) {
    struct epoll_event event = {0};
    int error = 0;
    no_cancel_enter();
    pthread_mutex_lock(&vmm_mutex);
    vmm_handle_entry *h = vmm_find(handle);
    if (h != NULL) {
        vmm_allocation *a = h->allocation;
        if (a->exports < 0) {
            a->exports = vmm_create_tracker(a);
            if (a->exports >= 0) {
                a->next_export = vmm_exports;
                vmm_exports = a;
            }
        }
        if (a->exports < 0 || vmm_tracker_ctl(a, EPOLL_CTL_ADD, fd, &event) != 0) {
            error = errno;
        }
    }
    pthread_mutex_unlock(&vmm_mutex);
    no_cancel_leave();
    if (error) LOG_WARN("Unable to track exported VMM fd %d: %s", fd, strerror(error));
}

/* Pin the charge across the unlocked import. Unknown fds pass through. */
int vmm_import_begin(int fd, vmm_handle_entry **out) {
    struct epoll_event event = {0};
    int ret = 0;
    *out = NULL;
    pthread_mutex_lock(&vmm_mutex);
    for (vmm_allocation *a = vmm_exports; a != NULL; a = a->next_export) {
        if (vmm_tracker_ctl(a, EPOLL_CTL_MOD, fd, &event) != 0) continue;
        *out = calloc(1, sizeof(**out));
        if (*out == NULL) {
            ret = -1;
        } else {
            a->handles++;
            (*out)->allocation = a;
        }
        break;
    }
    pthread_mutex_unlock(&vmm_mutex);
    return ret;
}

void vmm_import_end(vmm_handle_entry *pending, CUmemGenericAllocationHandle handle, int imported) {
    if (pending == NULL) return;
    pthread_mutex_lock(&vmm_mutex);
    vmm_handle_entry *existing = imported ? vmm_find(handle) : NULL;
    if (imported && existing == NULL) {
        pending->handle = handle;
        pending->refs = 1;
        pending->next = vmm_handles;
        vmm_handles = pending;
    } else {
        if (existing != NULL) existing->refs++;
        vmm_put_allocation(pending->allocation);
        free(pending);
    }
    pthread_mutex_unlock(&vmm_mutex);
}

void vmm_handle_retained(CUmemGenericAllocationHandle handle) {
    pthread_mutex_lock(&vmm_mutex);
    vmm_handle_entry *h = vmm_find(handle);
    if (h != NULL) h->refs++;
    pthread_mutex_unlock(&vmm_mutex);
}

void vmm_handle_released(CUmemGenericAllocationHandle handle) {
    pthread_mutex_lock(&vmm_mutex);
    vmm_handle_entry *h = vmm_find(handle);
    if (h != NULL && h->refs > 0) {
        h->refs--;
        vmm_maybe_drop(h);
    }
    pthread_mutex_unlock(&vmm_mutex);
}

/* Called before the driver cuMemMap. For a tracked handle, takes a temporary
 * reference so a concurrent release cannot drop the charge before the mapping
 * is recorded. *out stays NULL for untracked handles. Returns -1 on OOM. */
int vmm_map_begin(CUmemGenericAllocationHandle handle, vmm_map_entry **out) {
    vmm_map_entry *m = calloc(1, sizeof(*m));
    int ret = 0;
    *out = NULL;
    pthread_mutex_lock(&vmm_mutex);
    vmm_handle_entry *h = vmm_find(handle);
    if (h != NULL && m != NULL) {
        h->refs++;
        m->h = h;
        *out = m;
        m = NULL;
    } else if (h != NULL) {
        ret = -1;
    }
    pthread_mutex_unlock(&vmm_mutex);
    free(m);
    return ret;
}

/* Called after the driver cuMemMap: records the mapping if it succeeded and
 * drops the temporary reference. */
void vmm_map_end(vmm_map_entry *m, CUdeviceptr ptr, int mapped) {
    if (m == NULL) return;
    pthread_mutex_lock(&vmm_mutex);
    vmm_handle_entry *h = m->h;
    if (mapped) {
        m->ptr = ptr;
        m->next = vmm_maps;
        vmm_maps = m;
        h->nmaps++;
        m = NULL;
    }
    h->refs--;
    vmm_maybe_drop(h);
    pthread_mutex_unlock(&vmm_mutex);
    free(m);
}

void vmm_unmapped(CUdeviceptr ptr, size_t size) {
    pthread_mutex_lock(&vmm_mutex);
    vmm_map_entry **mp = &vmm_maps;
    while (*mp != NULL) {
        vmm_map_entry *m = *mp;
        if (m->ptr >= ptr && m->ptr - ptr < size) {
            *mp = m->next;
            m->h->nmaps--;
            vmm_maybe_drop(m->h);
            free(m);
        } else {
            mp = &m->next;
        }
    }
    pthread_mutex_unlock(&vmm_mutex);
}

int allocate_raw(CUdeviceptr *dptr, size_t size) {
    return add_chunk(dptr, size);
}

static graph_charge_entry *graph_free_begin(CUdeviceptr ptr);
static void graph_free_end(graph_charge_entry *entry, int released);

/** Serialize a native free and its accounting with submissions using the same graph output. */
int free_raw(CUdeviceptr dptr) {
    graph_charge_entry *entry = graph_free_begin(dptr);
    CUresult res = remove_chunk(device_overallocated, dptr);
    graph_free_end(entry, res == CUDA_SUCCESS);
    return res;
}

int remove_chunk_async(
    allocated_list *a_list, CUdeviceptr dptr, CUstream hStream) {
    allocated_list_entry *val = allocated_list_find(a_list, dptr);
    if (val == NULL && device_overallocated != NULL) {
        a_list = device_overallocated;
        val = allocated_list_find(a_list, dptr);
    }
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemFreeAsync, dptr, hStream);
    if (val != NULL && res == CUDA_SUCCESS) {
        CUstreamCaptureStatus cap = CU_STREAM_CAPTURE_STATUS_NONE;
        cuuint64_t capid;
        CUgraph capgraph;
        int query = a_list == device_allocasync && val->entry->pool != NULL &&
                    graph_capture_info(hStream, &cap, &capid, &capgraph) == CUDA_SUCCESS &&
                    cap == CU_STREAM_CAPTURE_STATUS_NONE;
        refund_chunk(a_list, val, query);
    }
    return res;
}

/** Keep asynchronous free tracking within the capture transition lock. */
int free_raw_async(CUdeviceptr dptr, CUstream hStream) {
    pthread_mutex_lock(&mutex);
    int pooled = allocated_list_find(device_allocasync, dptr) != NULL;
    pthread_mutex_unlock(&mutex);
    /* The driver can release a cuMemAlloc block after the refund here. */
    module_graph_enter_gate(!pooled, 0);
    memory_op_enter();
    graph_charge_entry *entry = graph_free_begin(dptr);
    pthread_mutex_lock(&mutex);
    CUresult res = remove_chunk_async(device_allocasync, dptr, hStream);
    int released = res == CUDA_SUCCESS;
    if (released) {
        CUstreamCaptureStatus cap;
        cuuint64_t id;
        CUgraph graph;
        graph_capture_info(hStream, &cap, &id, &graph);
        released = cap == CU_STREAM_CAPTURE_STATUS_NONE;
        if (!released) graph_mark_free(graph, dptr);
    }
    graph_free_end(entry, released);
    pthread_mutex_unlock(&mutex);
    memory_op_leave();
    module_graph_leave();
    return res;
}

typedef struct graph_group {
    CUgraph graph;
    CUgraph owner;
    uint64_t root;
    int refs;
    size_t total[CUDA_DEVICE_MAX_COUNT];
    size_t temporary[CUDA_DEVICE_MAX_COUNT];
    size_t pending[CUDA_DEVICE_MAX_COUNT];
    struct graph_group *next;
} graph_group;

struct graph_charge_entry {
    CUgraph graph;       /* NULL once the graph is destroyed */
    CUdevice dev;
    size_t size;
    CUdeviceptr ptr;
    CUdeviceptr start, end;  /* charged part, shrinks when a later allocation reuses it */
    cuuint64_t capid;    /* stream capture it was recorded in, 0 for explicit nodes */
    int capturing;       /* that capture has not ended yet */
    int aborted;         /* capture ended without a graph, but a launch made the memory */
    CUcontext ctx;       /* the capture's context */
    cuuint64_t ctx_id;
    int has_free;
    int refs;            /* Executable graphs and external frees holding this entry. */
    int launched;        /* an exec of the graph was launched */
    int uploaded;        /* live execs that uploaded it; the driver allocates it only at launch */
    int launching;       /* admitted submissions not yet returned by the driver */
    int resident;
    int held;
    uint64_t freed;
    uint64_t generation;
    pthread_mutex_t lifetime_mutex;
    graph_group *group;
    struct graph_charge_entry *next;
};
typedef struct graph_exec_link {
    graph_charge_entry *entry;
    uint64_t freed;
    uint64_t generation;
    uint64_t saved_freed, saved_generation;
    int has_free, is_free, free_done, saved_free_done;
    int uploaded;        /* this exec holds the entry's backing through an upload */
    struct graph_exec_link *update_next;
    struct graph_exec_link *next;
} graph_exec_link;

typedef struct graph_stream_key {
    CUcontext ctx;
    cuuint64_t ctx_id;
    CUstream stream;
    cuuint64_t id;
    uint64_t thread;
    uint64_t epoch;
    int native_id;
    int known;
} graph_stream_key;

struct graph_exec_state {
    CUgraphExec exec;
    CUevent done;
    CUcontext event_ctx;
    cuuint64_t event_ctx_id;
    CUevent prepared_event;
    CUevent free_event, prepared_free_event;
    CUcontext free_event_ctx;
    cuuint64_t free_event_ctx_id;
    int free_recorded, upload;
    graph_stream_key key, saved_key;
    graph_stream_key free_key;
    graph_group *group;
    graph_exec_link *entries;
    graph_exec_link *updates;
    pthread_mutex_t submit_mutex;
    int users;
    int entries_released;
    int launched;
    int has_frees;
    int fast;
    int was_active;
    int context_dead;
    int active;
    int recorded;
    int pending;
    int retired;
    uint64_t submitted;
    uint64_t free_submitted;
    /* Shared by the states an executable graph has had across updates. */
    uint64_t lineage;
    size_t temporary[CUDA_DEVICE_MAX_COUNT];
    struct graph_exec_state *active_next;
    struct graph_exec_state *next;
};
typedef struct capture_link {
    CUstream stream;
    CUgraph graph;
    CUcontext ctx;
    cuuint64_t ctx_id;
    cuuint64_t id;
    uint64_t thread;
    uint64_t token;
    CUstreamCaptureMode mode;
    struct capture_link *next;
} capture_link;
static capture_link *capture_links;
static uint64_t capture_serial;
static graph_charge_entry *graph_charges;
static graph_group *graph_groups;
static graph_exec_state *graph_states;
static graph_exec_state *graph_active;
static graph_exec_state *graph_last_exec;
static uint64_t graph_lineage_serial;
static pthread_mutex_t graph_mutex = PTHREAD_MUTEX_INITIALIZER;

/* Graph bookkeeping can wait in lock_shrreg with graph_mutex held. */
static void graph_lock(void) {
    no_cancel_enter();
    pthread_mutex_lock(&graph_mutex);
}

static void graph_unlock(void) {
    pthread_mutex_unlock(&graph_mutex);
    no_cancel_leave();
}

static size_t graph_charged[CUDA_DEVICE_MAX_COUNT];
static size_t graph_reserved[CUDA_DEVICE_MAX_COUNT];
static int graph_submitted[CUDA_DEVICE_MAX_COUNT];
static size_t graph_total[CUDA_DEVICE_MAX_COUNT];
static size_t graph_persistent[CUDA_DEVICE_MAX_COUNT];
static size_t graph_pending_peak[CUDA_DEVICE_MAX_COUNT];
static size_t graph_active_bytes[CUDA_DEVICE_MAX_COUNT];
static unsigned int graph_pending_dirty;
static int graph_active_dirty;
static uint64_t graph_thread_serial, graph_stream_epoch;
static uint64_t graph_submit_serial;
static uint64_t graph_root_serial;
static _Thread_local uint64_t graph_thread_id;
static CUcontext graph_primary_ctx[CUDA_DEVICE_MAX_COUNT];
static cuuint64_t graph_primary_ctx_id[CUDA_DEVICE_MAX_COUNT];

static void graph_exec_maybe_free(graph_exec_state *s);
static int graph_query_begin(CUstreamCaptureMode *mode);
static void graph_query_end(CUstreamCaptureMode mode);

/** Release a graph group after its final reference is dropped. */
static void graph_group_put(graph_group *group) {
    if (group == NULL || --group->refs != 0) return;
    graph_group **pp = &graph_groups;
    while (*pp != group) pp = &(*pp)->next;
    *pp = group->next;
    free(group);
}

/** Resolve a live root without reusing a retired graph handle's identity. */
static uint64_t graph_root_id(CUgraph owner) {
    if (owner == NULL) return 0;
    for (graph_group *g = graph_groups; g != NULL; g = g->next) {
        if (g->owner == owner) return g->root;
    }
    return 0;
}

/** Sum pending allocations sharing a stable root identity. */
static size_t graph_pending_total(uint64_t root, int dev) {
    size_t total = 0;
    for (graph_group *g = graph_groups; g != NULL; g = g->next) {
        if (g->root == root) total += g->pending[dev];
    }
    return total;
}

/** Add a pending allocation and update its owning root's cached demand. */
static void graph_pending_add(graph_group *group, int dev, size_t bytes) {
    group->pending[dev] += bytes;
    size_t total = graph_pending_total(group->root, dev);
    if (total > graph_pending_peak[dev]) graph_pending_peak[dev] = total;
}

/** Remove a pending allocation and invalidate its cached peak when needed. */
static void graph_pending_remove(graph_group *group, int dev, size_t bytes) {
    if (graph_pending_total(group->root, dev) == graph_pending_peak[dev]) graph_pending_dirty |= 1u << dev;
    group->pending[dev] -= bytes;
}

/** Move an allocation's charge between pending and persistent demand. */
static void graph_entry_update(graph_charge_entry *e) {
    int resident = e->launched || e->launching || e->uploaded;
    int held = resident || e->freed == 0;
    if (resident == e->resident && held == e->held) return;
    if (e->held) {
        if (e->resident) graph_persistent[e->dev] -= e->size;
        else graph_pending_remove(e->group, e->dev, e->size);
    }
    if (held) {
        if (resident) graph_persistent[e->dev] += e->size;
        else graph_pending_add(e->group, e->dev, e->size);
    }
    e->resident = resident;
    e->held = held;
}

/** Retire confirmed external frees without releasing a newer allocation generation. */
static int graph_complete_frees(graph_exec_state *s, int completed) {
    int pending = 0;
    for (graph_exec_link *l = s->updates; l != NULL; l = l->update_next) {
        if (!l->is_free || l->free_done) continue;
        if (l->entry->launching) return 0;
        pending = 1;
    }
    if (pending && !completed) {
        if (!s->free_recorded) return 0;
        for (capture_link *l = capture_links; l != NULL; l = l->next) {
            if (l->mode == CU_STREAM_CAPTURE_MODE_GLOBAL || l->thread == graph_thread_id) return 0;
        }
        CUstreamCaptureMode mode;
        if (!graph_query_begin(&mode)) return 0;
        CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuEventQuery, s->free_event);
        graph_query_end(mode);
        if (res != CUDA_SUCCESS) return 0;
    }
    for (graph_exec_link *l = s->updates; l != NULL; l = l->update_next) {
        if (!l->is_free || l->free_done) continue;
        graph_charge_entry *e = l->entry;
        if (e->generation == l->generation && e->freed == l->freed) {
            e->launched = 0;
            e->freed++;
            graph_entry_update(e);
            for (graph_exec_state *other = graph_states; other != NULL; other = other->next) {
                for (graph_exec_link *a = other->entries; a != NULL; a = a->next) {
                    if (a->entry == e && !a->is_free) other->launched = 0;
                }
            }
        }
        l->free_done = 1;
    }
    return 1;
}

/** Compare stream identities while accounting for context, thread, and handle reuse. */
static int graph_stream_equal(const graph_stream_key *a, const graph_stream_key *b) {
    if (!a->known || !b->known || a->ctx != b->ctx || a->ctx_id != b->ctx_id ||
        a->native_id != b->native_id) return 0;
    if (a->native_id) return a->id == b->id;
    return a->stream == b->stream && a->thread == b->thread && a->epoch == b->epoch;
}

/** Resolve stream identity across contexts, threads, and handle reuse. */
static CUresult graph_stream_info(CUstream stream, graph_stream_key *key) {
    memset(key, 0, sizeof(*key));
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuStreamGetCtx, stream, &key->ctx);
    if (res != CUDA_SUCCESS) return res;
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuCtxGetId) != NULL) {
        res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetId, key->ctx, &key->ctx_id);
        if (res != CUDA_SUCCESS) return res;
    }
    key->stream = stream == NULL ? CU_STREAM_LEGACY : stream;
    if (key->stream == CU_STREAM_PER_THREAD) {
        if (graph_thread_id == 0) graph_thread_id = ++graph_thread_serial;
        key->thread = graph_thread_id;
    }
    key->known = 1;
    key->native_id = CUDA_FIND_ENTRY(cuda_library_entry, cuStreamGetId) != NULL &&
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuStreamGetId, stream, &key->id) == CUDA_SUCCESS;
    return CUDA_SUCCESS;
}

/** Track an executable graph as active until its submitted GPU work completes. */
static void graph_active_add(graph_exec_state *s) {
    if (s->active) return;
    s->active = 1;
    s->active_next = graph_active;
    graph_active = s;
    graph_active_dirty = 1;
}

/** Remove an executable graph from the active list and invalidate cached demand. */
static void graph_active_remove(graph_exec_state *s) {
    if (!s->active) return;
    graph_exec_state **pp = &graph_active;
    while (*pp != s) pp = &(*pp)->active_next;
    *pp = s->active_next;
    s->active = 0;
    s->active_next = NULL;
    graph_active_dirty = 1;
}

/** Relax only internal queries and retain the caller's interaction mode. */
static int graph_query_begin(CUstreamCaptureMode *mode) {
    *mode = CU_STREAM_CAPTURE_MODE_RELAXED;
    return CUDA_FIND_ENTRY(cuda_library_entry, cuThreadExchangeStreamCaptureMode) != NULL &&
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuThreadExchangeStreamCaptureMode, mode) == CUDA_SUCCESS;
}

/** Restore the capture interaction mode after internal driver queries. */
static void graph_query_end(CUstreamCaptureMode mode) {
    CUDA_OVERRIDE_CALL(cuda_library_entry, cuThreadExchangeStreamCaptureMode, &mode);
}

/** Retire completed work while suppressing queries during capture. */
static void graph_poll_active(void) {
    /* GLOBAL capture protects every thread until native capture termination. */
    for (capture_link *l = capture_links; l != NULL; l = l->next) {
        if (l->mode == CU_STREAM_CAPTURE_MODE_GLOBAL || l->thread == graph_thread_id) return;
    }
    CUstreamCaptureMode mode;
    if (graph_active == NULL || !graph_query_begin(&mode)) return;
    for (graph_exec_state *s = graph_active, *next; s != NULL; s = next) {
        next = s->active_next;
        if (s->active && s->recorded && !s->pending &&
            CUDA_OVERRIDE_CALL(cuda_library_entry, cuEventQuery, s->done) == CUDA_SUCCESS &&
            graph_complete_frees(s, 0))
            graph_active_remove(s);
        graph_exec_maybe_free(s);
    }
    graph_query_end(mode);
}

/** Refresh retained graph-pool backing and conservatively preserve charges on query failure. */
static void graph_refresh_pool(unsigned int trim_mask) {
    /* Trim and the graph memory attributes are legal during any capture. */
    for (capture_link *l = capture_links; l != NULL; l = l->next) {
        if (l->thread == graph_thread_id) return;
    }
    CUstreamCaptureMode mode;
    int relaxed = 0;
    for (int dev = 0; dev < CUDA_DEVICE_MAX_COUNT; dev++) {
        int tracked = graph_total[dev] != 0;
        if (!tracked && graph_charged[dev] == 0) continue;
        if (!relaxed && !graph_query_begin(&mode)) {
            for (int d = 0; d < CUDA_DEVICE_MAX_COUNT; d++) {
                if (graph_submitted[d] && graph_charged[d] > graph_reserved[d])
                    graph_reserved[d] = graph_charged[d];
            }
            return;
        }
        relaxed = 1;
        /* Release unused backing only when admission needs more space. */
        if ((trim_mask & (1u << dev)) && CUDA_FIND_ENTRY(cuda_library_entry, cuDeviceGraphMemTrim) != NULL)
            CUDA_OVERRIDE_CALL(cuda_library_entry, cuDeviceGraphMemTrim, dev);
        cuuint64_t reserved;
        if (CUDA_FIND_ENTRY(cuda_library_entry, cuDeviceGetGraphMemAttribute) != NULL &&
            CUDA_OVERRIDE_CALL(cuda_library_entry, cuDeviceGetGraphMemAttribute, dev,
                CU_GRAPH_MEM_ATTR_RESERVED_MEM_CURRENT, &reserved) == CUDA_SUCCESS) {
            graph_reserved[dev] = reserved;
        } else if (graph_submitted[dev] && graph_charged[dev] > graph_reserved[dev]) {
            /* A failed query cannot establish that cached backing was freed. */
            graph_reserved[dev] = graph_charged[dev];
        }
    }
    if (relaxed) graph_query_end(mode);
}

static void graph_refresh(void) {
    graph_poll_active();
    graph_refresh_pool(0);
}

/* Stream choices of executable graphs tried before bounding them instead. */
#define GRAPH_LINEAGE_COMBOS 64

/** Bound active demand by every temporary allocation when bookkeeping memory is short. */
static void graph_active_all(void) {
    for (graph_exec_state *s = graph_active; s != NULL; s = s->active_next) {
        for (int dev = 0; dev < CUDA_DEVICE_MAX_COUNT; dev++) graph_active_bytes[dev] += s->temporary[dev];
    }
}

/** Refresh cached peaks only when graph or execution state changes. */
static void graph_update_cache(void) {
    for (int dev = 0; dev < CUDA_DEVICE_MAX_COUNT; dev++) {
        if (!(graph_pending_dirty & (1u << dev))) continue;
        graph_pending_peak[dev] = 0;
        for (graph_group *g = graph_groups; g != NULL; g = g->next) {
            size_t total = graph_pending_total(g->root, dev);
            if (total > graph_pending_peak[dev]) graph_pending_peak[dev] = total;
        }
    }
    graph_pending_dirty = 0;
    if (!graph_active_dirty) return;
    memset(graph_active_bytes, 0, sizeof(graph_active_bytes));
    graph_active_dirty = 0;
    int n = 0;
    for (graph_exec_state *s = graph_active; s != NULL; s = s->active_next) n++;
    if (n == 0) return;
    /* Graph memory used on a stream stays in use for the stream's later
     * work, so a stream is charged its largest temporary allocation while
     * any of its states can run. Launches of one executable graph run in
     * turn, also across updates, so an executable graph whose states are on
     * several streams needs only one of those streams at a time. Each choice
     * of stream is tried and the largest total is kept. */
    graph_exec_state **state = malloc(n * sizeof(*state));
    int *ints = malloc(7 * (size_t)n * sizeof(int));
    size_t (*peak)[CUDA_DEVICE_MAX_COUNT] = malloc(n * sizeof(*peak));
    if (state == NULL || ints == NULL || peak == NULL) {
        free(state); free(ints); free(peak);
        graph_active_all();
        return;
    }
    int *group = ints, *head = ints + n, *start = ints + 2 * n, *count = ints + 3 * n;
    int *member = ints + 4 * n, *forced = ints + 5 * n, *mark = ints + 6 * n;
    int groups = 0, i = 0;
    for (graph_exec_state *s = graph_active; s != NULL; s = s->active_next) state[i++] = s;
    /* Group the states by stream once; unknown streams stay apart. */
    for (i = 0; i < n; i++) {
        group[i] = -1;
        for (int j = 0; j < i; j++) {
            if (graph_stream_equal(&state[i]->key, &state[j]->key)) {
                group[i] = group[j];
                break;
            }
        }
        if (group[i] < 0) {
            group[i] = groups;
            forced[groups] = 0;
            mark[groups] = 0;
            memset(peak[groups], 0, sizeof(peak[groups]));
            groups++;
        }
        for (int dev = 0; dev < CUDA_DEVICE_MAX_COUNT; dev++) {
            if (state[i]->temporary[dev] > peak[group[i]][dev]) peak[group[i]][dev] = state[i]->temporary[dev];
        }
        head[i] = i;
        for (int j = 0; j < i && state[i]->lineage != 0; j++) {
            if (state[j]->lineage == state[i]->lineage) {
                head[i] = head[j];
                break;
            }
        }
    }
    /* List the streams of each executable graph. One with a single stream
     * always keeps that stream in use. */
    int used = 0, combos = 1;
    for (i = 0; i < n; i++) {
        if (head[i] != i) continue;
        start[i] = used;
        count[i] = 0;
        for (int j = i; j < n; j++) {
            if (head[j] != i) continue;
            int k;
            for (k = start[i]; k < used && member[k] != group[j]; k++) {}
            if (k == used) {
                member[used++] = group[j];
                count[i]++;
            }
        }
        if (count[i] == 1) forced[member[start[i]]] = 1;
        else if (combos <= GRAPH_LINEAGE_COMBOS) combos *= count[i];
    }
    size_t base[CUDA_DEVICE_MAX_COUNT] = {0};
    for (int g = 0; g < groups; g++) {
        if (!forced[g]) continue;
        for (int dev = 0; dev < CUDA_DEVICE_MAX_COUNT; dev++) base[dev] += peak[g][dev];
    }
    if (combos > GRAPH_LINEAGE_COMBOS) {
        /* Too many choices to try. Counting every stream, and counting each
         * executable graph by its largest stream beside the streams always
         * in use, both bound every choice, so the smaller one is kept. */
        size_t every[CUDA_DEVICE_MAX_COUNT] = {0};
        size_t each[CUDA_DEVICE_MAX_COUNT];
        memcpy(each, base, sizeof(each));
        for (int g = 0; g < groups; g++) {
            for (int dev = 0; dev < CUDA_DEVICE_MAX_COUNT; dev++) every[dev] += peak[g][dev];
        }
        for (i = 0; i < n; i++) {
            if (head[i] != i || count[i] < 2) continue;
            for (int dev = 0; dev < CUDA_DEVICE_MAX_COUNT; dev++) {
                size_t largest = 0;
                for (int k = start[i]; k < start[i] + count[i]; k++) {
                    if (!forced[member[k]] && peak[member[k]][dev] > largest) largest = peak[member[k]][dev];
                }
                each[dev] += largest;
            }
        }
        for (int dev = 0; dev < CUDA_DEVICE_MAX_COUNT; dev++)
            graph_active_bytes[dev] = each[dev] < every[dev] ? each[dev] : every[dev];
    } else {
        for (int c = 0; c < combos; c++) {
            size_t sum[CUDA_DEVICE_MAX_COUNT];
            memcpy(sum, base, sizeof(sum));
            int rest = c;
            for (i = 0; i < n; i++) {
                if (head[i] != i || count[i] < 2) continue;
                int g = member[start[i] + rest % count[i]];
                rest /= count[i];
                if (forced[g] || mark[g] == c + 1) continue;
                mark[g] = c + 1;
                for (int dev = 0; dev < CUDA_DEVICE_MAX_COUNT; dev++) sum[dev] += peak[g][dev];
            }
            for (int dev = 0; dev < CUDA_DEVICE_MAX_COUNT; dev++) {
                if (sum[dev] > graph_active_bytes[dev]) graph_active_bytes[dev] = sum[dev];
            }
        }
    }
    free(state); free(ints); free(peak);
}

/** Combine cached pending and active graph demand. */
static size_t graph_logical_wanted(int dev) {
    size_t want = graph_persistent[dev] + graph_active_bytes[dev];
    if (graph_pending_peak[dev] > want) want = graph_pending_peak[dev];
    return want;
}

/** Include retained driver backing in the quota charge. */
static size_t graph_wanted(int dev) {
    size_t want = graph_logical_wanted(dev);
    return graph_reserved[dev] > want ? graph_reserved[dev] : want;
}

/** Trim only devices whose maximum refund can cover the quota shortfall. */
static unsigned int graph_trim_mask(int dev, size_t addon) {
    CUdevice current = dev;
    if (current == -1 && cuCtxGetDevice(&current) != CUDA_SUCCESS) return 0;
    if (current < 0 || current >= CUDA_DEVICE_MAX_COUNT) return 0;
    graph_lock();
    graph_update_cache();
    size_t logical = graph_logical_wanted(current);
    size_t refundable = graph_charged[current] > logical ? graph_charged[current] - logical : 0;
    lock_shrreg();
    uint64_t limit = get_current_device_memory_limit(current);
    size_t usage = get_gpu_memory_usage(cuda_to_nvml_map(current));
    unlock_shrreg();
    unsigned int mask = 0;
    if (refundable != 0 && limit != 0 && (usage > limit || addon > limit - usage)) {
        size_t remaining = usage > refundable ? usage - refundable : 0;
        if (remaining <= limit && addon <= limit - remaining) mask = 1u << current;
    }
    graph_unlock();
    return mask;
}

/** Apply cached graph demand changes under the shared quota lock. GRAPH_TRY checks
 *  the limit without counting a refusal. */
#define GRAPH_TRY 2
static int graph_rebalance(int check) {
    graph_update_cache();
    int ret = 0;
    for (int dev = 0; dev < CUDA_DEVICE_MAX_COUNT; dev++) {
        size_t want = graph_wanted(dev);
        size_t have = graph_charged[dev];
        if (want > have) {
            if (check) {
                /* Freed memory that stream-ordered pools keep can be trimmed
                 * to make room, as for any other reservation. */
                if (reserve_device_memory_impl(dev, want - have) != 0 &&
                    (!async_pool_reclaim(dev) ||
                     reserve_device_memory_impl(dev, want - have) != 0)) {
                    if (check != GRAPH_TRY) count_memory_refusal(dev);
                    ret = CUDA_ERROR_OUT_OF_MEMORY;
                    continue;
                }
            } else {
                lock_shrreg();
                add_gpu_device_memory_usage(getpid(), dev, want - have, 2);
                unlock_shrreg();
            }
            graph_charged[dev] = want;
        } else if (want < have) {
            release_device_memory(dev, have - want);
            graph_charged[dev] = want;
        }
    }
    return ret;
}

static void graph_reclaim(unsigned int trim_mask) {
    graph_lock();
    graph_poll_active();
    graph_refresh_pool(trim_mask);
    graph_rebalance(0);
    graph_unlock();
}

void graph_pool_trimmed(void) {
    graph_reclaim(0);
}

/** Remove an allocation and its executable references from cached demand. */
static void graph_drop_entry(graph_charge_entry *e) {
    for (graph_exec_state *s = graph_states; s != NULL; s = s->next) {
        graph_exec_link **update = &s->updates;
        while (*update != NULL) {
            if ((*update)->entry == e) *update = (*update)->update_next;
            else update = &(*update)->update_next;
        }
        graph_exec_link **lp = &s->entries;
        while (*lp != NULL) {
            if ((*lp)->entry == e) {
                graph_exec_link *l = *lp;
                *lp = l->next;
                free(l);
            } else {
                lp = &(*lp)->next;
            }
        }
    }
    graph_charge_entry **pp = &graph_charges;
    while (*pp != e) pp = &(*pp)->next;
    *pp = e->next;
    graph_group *group = e->group;
    group->total[e->dev] -= e->size;
    graph_total[e->dev] -= e->size;
    if (e->has_free) group->temporary[e->dev] -= e->size;
    if (e->held) {
        if (e->resident) graph_persistent[e->dev] -= e->size;
        else graph_pending_remove(group, e->dev, e->size);
    }
    pthread_mutex_destroy(&e->lifetime_mutex);
    free(e);
    graph_group_put(group);
}

/** Reserve quota and bookkeeping before adding a graph allocation. */
int graph_alloc_begin(CUgraph graph, CUdevice dev, size_t size, cuuint64_t capid, int capturing,
                      graph_charge_entry **out) {
    *out = NULL;
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) return CUDA_SUCCESS;
    int count;
    CUresult valid = CUDA_OVERRIDE_CALL(cuda_library_entry, cuDeviceGetCount, &count);
    if (valid != CUDA_SUCCESS) return valid;
    if (dev >= count) return CUDA_SUCCESS;
    graph_charge_entry *g = calloc(1, sizeof(*g));
    if (g == NULL) return CUDA_ERROR_OUT_OF_MEMORY;
    if (pthread_mutex_init(&g->lifetime_mutex, NULL) != 0) {
        free(g);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    g->graph = graph;
    g->dev = dev;
    g->size = size;
    g->capid = capid;
    g->capturing = capturing;
    graph_lock();
    for (capture_link *l = capture_links; l != NULL && capid != 0; l = l->next) {
        if (l->id != capid) continue;
        g->ctx = l->ctx;
        g->ctx_id = l->ctx_id;
        break;
    }
    graph_group *group;
    for (group = graph_groups; group != NULL; group = group->next) {
        if (group->graph == graph) break;
    }
    if (group == NULL) {
        group = calloc(1, sizeof(*group));
        if (group == NULL) {
            pthread_mutex_destroy(&g->lifetime_mutex);
            free(g);
            graph_unlock();
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        group->graph = graph;
        group->owner = graph;
        group->root = graph_root_id(graph);
        if (group->root == 0) group->root = ++graph_root_serial;
        group->next = graph_groups;
        graph_groups = group;
    }
    g->group = group;
    group->refs++;
    group->total[dev] += size;
    graph_total[dev] += size;
    /* It may reuse memory the graph has freed; graph_alloc_end() tells by the address. */
    g->held = group->temporary[dev] < size;
    if (g->held) graph_pending_add(group, dev, size);
    g->next = graph_charges;
    graph_charges = g;
    if (!capturing) graph_refresh();
    int ret = graph_rebalance(1);
    if (ret != 0) {
        graph_drop_entry(g);
        if (!capturing) graph_refresh();
        graph_rebalance(0);
    } else {
        g->refs++;  /* until graph_alloc_end: a teardown cannot free it meanwhile */
        *out = g;
    }
    graph_unlock();
    return ret;
}

static void graph_entry_put(graph_charge_entry *entry);

/** Commit a graph allocation or roll back its reservation after native failure. */
void graph_alloc_end(graph_charge_entry *entry, CUdeviceptr ptr, CUresult result) {
    if (entry == NULL) return;
    graph_lock();
    if (result == CUDA_SUCCESS) {
        entry->ptr = ptr;
        entry->start = ptr;
        entry->end = ptr + entry->size;
        /* The graph reuses freed memory at its old address. Charge it to the newest allocation only. */
        for (graph_charge_entry *g = entry->next; g != NULL; g = g->next) {
            if (g->group != entry->group || g->dev != entry->dev || !g->has_free || g->resident ||
                g->start >= entry->end || g->end <= entry->start) continue;
            if (entry->start <= g->start) g->start = entry->end < g->end ? entry->end : g->end;
            else if (entry->end >= g->end) g->end = entry->start;
            size_t bytes = g->size - (g->end - g->start);
            if (g->held) graph_pending_remove(g->group, g->dev, bytes);
            g->group->total[g->dev] -= bytes;
            g->group->temporary[g->dev] -= bytes;
            graph_total[g->dev] -= bytes;
            g->size -= bytes;
        }
        graph_entry_update(entry);
        if (graph_rebalance(GRAPH_TRY) != 0) {
            /* Not reused and over the limit: the launch check refuses the graph. */
            entry->freed = 1;
            graph_entry_update(entry);
            graph_rebalance(0);
        }
        graph_entry_put(entry);
    } else {
        int capturing = entry->capturing;
        graph_drop_entry(entry);
        if (!capturing) graph_refresh();
        graph_rebalance(0);
    }
    graph_unlock();
}

/** Record captured allocations against cached state until pre-admission is available. */
int graph_record(CUgraph graph, CUdevice dev, size_t size, CUdeviceptr ptr, cuuint64_t capid) {
    graph_charge_entry *entry;
    int ret = graph_alloc_begin(graph, dev, size, capid, 1, &entry);
    if (ret == CUDA_SUCCESS) graph_alloc_end(entry, ptr, CUDA_SUCCESS);
    return ret;
}

/** Record graph-owned frees without driver queries during capture. */
void graph_mark_free(CUgraph graph, CUdeviceptr ptr) {
    graph_lock();
    for (graph_charge_entry *g = graph_charges; g != NULL; g = g->next) {
        if (g->ptr == ptr && g->graph == graph && !g->has_free) {
            g->has_free = 1;
            g->group->temporary[g->dev] += g->size;
            graph_entry_update(g);
        }
    }
    /* Recording a free node may run during capture, so defer driver queries. */
    graph_rebalance(0);
    graph_unlock();
}

/** Pin the allocation under graph_mutex and wait for its lifetime lock outside both global locks. */
static graph_charge_entry *graph_free_begin(CUdeviceptr ptr) {
    if (ptr == 0) return NULL;
    graph_lock();
    graph_charge_entry *entry = graph_charges;
    while (entry != NULL && entry->ptr != ptr) entry = entry->next;
    if (entry != NULL) entry->refs++;
    graph_unlock();
    if (entry != NULL) pthread_mutex_lock(&entry->lifetime_mutex);
    return entry;
}

/** Retire a detached allocation when no output, submission or free still needs it. */
static void graph_entry_put(graph_charge_entry *entry) {
    if (--entry->refs == 0 && entry->graph == NULL && !entry->launching && !entry->launched &&
        !entry->uploaded)
        graph_drop_entry(entry);
}

/** Release the pinned output and older temporaries that shared its address in the same graph. */
static void graph_free_end(graph_charge_entry *entry, int released) {
    if (entry == NULL && !released) return;
    graph_lock();
    if (entry != NULL && released && (!entry->capturing || entry->launched)) {
        entry->launched = 0;
        entry->freed++;
        graph_entry_update(entry);
        if (entry->group->temporary[entry->dev] != 0) {
            for (graph_charge_entry *g = entry->next; g != NULL; g = g->next) {
                if (g->group != entry->group || g->ptr != entry->ptr || !g->has_free ||
                    g->resident || g->freed) continue;
                g->freed++;
                graph_entry_update(g);
            }
        }
        for (graph_exec_state *s = graph_states; s != NULL; s = s->next) {
            for (graph_exec_link *l = s->entries; l != NULL; l = l->next) {
                if (l->entry == entry) s->launched = 0;
            }
        }
    }
    if (entry != NULL) {
        pthread_mutex_unlock(&entry->lifetime_mutex);
        graph_entry_put(entry);
    }
    if (released) graph_refresh();
    graph_rebalance(0);
    graph_unlock();
}

/** Return native capture state while preserving query failures. */
CUresult graph_capture_info(CUstream hStream, CUstreamCaptureStatus *cap, cuuint64_t *id, CUgraph *graph) {
    *cap = CU_STREAM_CAPTURE_STATUS_NONE;
    *id = 0;
    *graph = NULL;
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuStreamGetCaptureInfo_v3) != NULL) {
        return CUDA_OVERRIDE_CALL(cuda_library_entry, cuStreamGetCaptureInfo_v3, hStream, cap, id, graph,
                                   NULL, NULL, NULL);
    }
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuStreamGetCaptureInfo_v2, hStream, cap, id, graph, NULL, NULL);
}

static void graph_capture_drop_locked(cuuint64_t capid, int ctx_gone);
static pthread_key_t capture_exit_key;
static pthread_once_t capture_exit_once = PTHREAD_ONCE_INIT;
static int capture_exit_ready;

/** A thread's exit ends the captures of its per-thread default streams. */
static void capture_thread_exit(void *unused) {
    (void)unused;
    graph_lock();
    for (capture_link **pp = &capture_links; *pp != NULL;) {
        capture_link *l = *pp;
        if (l->stream == CU_STREAM_PER_THREAD && l->thread == graph_thread_id) {
            graph_capture_drop_locked(l->id, 0);
            *pp = l->next;
            free(l);
        } else {
            pp = &l->next;
        }
    }
    graph_rebalance(0);
    graph_unlock();
}

static void capture_exit_init(void) {
    capture_exit_ready = pthread_key_create(&capture_exit_key, capture_thread_exit) == 0;
}

/** Register a capture scope before entering the native capture call. */
int graph_capture_prepare(CUstream stream, CUstreamCaptureMode mode, uint64_t *token) {
    capture_link *l = calloc(1, sizeof(*l));
    if (l == NULL) return CUDA_ERROR_OUT_OF_MEMORY;
    l->stream = stream;
    l->mode = mode;
    if (stream == CU_STREAM_PER_THREAD) {
        /* Without the exit hook the capture could never be dropped. */
        pthread_once(&capture_exit_once, capture_exit_init);
        if (!capture_exit_ready || pthread_setspecific(capture_exit_key, (void *)1) != 0) {
            free(l);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetCurrent, &l->ctx);
        if (res != CUDA_SUCCESS) {
            free(l);
            return res;
        }
    } else if (CUDA_FIND_ENTRY(cuda_library_entry, cuStreamGetCtx) != NULL &&
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuStreamGetCtx, stream, &l->ctx) != CUDA_SUCCESS) {
        l->ctx = NULL;
    }
    if (l->ctx != NULL) l->ctx_id = graph_context_id(l->ctx);
    graph_lock();
    if (graph_thread_id == 0) graph_thread_id = ++graph_thread_serial;
    l->thread = graph_thread_id;
    l->token = ++capture_serial;
    *token = l->token;
    l->next = capture_links;
    capture_links = l;
    graph_unlock();
    return CUDA_SUCCESS;
}

/** Refund the allocations of a capture that ended without a graph. Memory a
 * launch already made stays charged until it is freed or its context is
 * destroyed (ctx_gone: that is happening now). */
static void graph_capture_drop_locked(cuuint64_t capid, int ctx_gone) {
    for (graph_charge_entry *g = graph_charges, *n; g != NULL && capid != 0; g = n) {
        n = g->next;
        if (!g->capturing || g->capid != capid) continue;
        g->capturing = 0;
        g->graph = NULL;
        if (!ctx_gone && (g->launched || g->launching)) {
            g->aborted = 1;
            continue;
        }
        g->launched = 0;
        g->freed++;
        graph_entry_update(g);
        if (g->refs == 0 && g->launching == 0) graph_drop_entry(g);
    }
}

/** Remove the capture scope identified by its token. */
void graph_capture_finish(uint64_t token) {
    graph_lock();
    capture_link **pp = &capture_links;
    while (*pp != NULL) {
        capture_link *l = *pp;
        if (l->token == token) {
            *pp = l->next;
            free(l);
            break;
        }
        pp = &l->next;
    }
    graph_unlock();
}

/** Whether a stream capture is being set up or running anywhere in the process. */
int graph_capture_in_progress(void) {
    graph_lock();
    int busy = capture_links != NULL;
    graph_unlock();
    return busy;
}

/** Record a successful capture or discard its scope after native failure. */
void graph_capture_started(uint64_t token, CUresult result) {
    if (result != CUDA_SUCCESS) {
        graph_capture_finish(token);
        return;
    }
    graph_lock();
    for (capture_link *l = capture_links; l != NULL; l = l->next) {
        if (l->token != token) continue;
        CUstreamCaptureStatus cap;
        cuuint64_t id = 0;
        CUgraph graph = NULL;
        if (graph_capture_info(l->stream, &cap, &id, &graph) == CUDA_SUCCESS &&
            cap != CU_STREAM_CAPTURE_STATUS_NONE) {
            l->id = id;
            l->graph = graph;
        }
        break;
    }
    graph_unlock();
}

/** Resolve a capture identity before native termination can mutate its scope. */
CUresult graph_capture_resolve(CUstream stream, cuuint64_t *id, uint64_t *token) {
    *token = 0;
    *id = 0;
    CUcontext ctx = NULL;
    if (stream == CU_STREAM_PER_THREAD) {
        CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetCurrent, &ctx);
        if (res != CUDA_SUCCESS) return res;
    }
    graph_lock();
    for (capture_link *l = capture_links; l != NULL; l = l->next) {
        if (l->stream != stream || (stream == CU_STREAM_PER_THREAD &&
            (l->thread != graph_thread_id || l->ctx != ctx))) continue;
        *token = l->token;
        *id = l->id;
        if (l->id != 0) break;
    }
    graph_unlock();
    return CUDA_SUCCESS;
}

/** Return the tracked capture token for callers that do not mutate native state. */
uint64_t graph_capture_token(CUstream stream, cuuint64_t *id) {
    uint64_t token;
    graph_capture_resolve(stream, id, &token);
    return token;
}


cuuint64_t graph_capture_id_of(CUgraph graph) {
    cuuint64_t id = 0;
    graph_lock();
    for (capture_link *l = capture_links; l != NULL; l = l->next) {
        if (l->graph == graph) {
            id = l->id;
            break;
        }
    }
    graph_unlock();
    return id;
}

/** Retain an allocation or external free in the executable's immutable snapshot. */
static int graph_exec_link_entry(graph_exec_state *s, graph_charge_entry *e, int is_free) {
    graph_exec_link *l = calloc(1, sizeof(*l));
    if (l == NULL) return CUDA_ERROR_OUT_OF_MEMORY;
    l->entry = e;
    l->has_free = e->has_free;
    l->is_free = is_free;
    l->free_done = 1;
    l->next = s->entries;
    s->entries = l;
    e->refs++;
    return CUDA_SUCCESS;
}

/** Read free nodes recursively before instantiation can make their execution possible. */
static CUresult graph_exec_collect_frees(graph_exec_state *s, CUgraph graph) {
    size_t count = 0;
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphGetNodes, graph, NULL, &count);
    if (res != CUDA_SUCCESS || count == 0) return res;
    if (count > SIZE_MAX / sizeof(CUgraphNode)) return CUDA_ERROR_OUT_OF_MEMORY;
    size_t capacity = count;
    CUgraphNode *nodes = calloc(count, sizeof(*nodes));
    if (nodes == NULL) return CUDA_ERROR_OUT_OF_MEMORY;
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphGetNodes, graph, nodes, &count);
    if (res == CUDA_SUCCESS && count > capacity) res = CUDA_ERROR_INVALID_VALUE;
    for (size_t i = 0; i < count && res == CUDA_SUCCESS; i++) {
        CUgraphNodeType type;
        res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphNodeGetType, nodes[i], &type);
        if (res != CUDA_SUCCESS) break;
        if (type == CU_GRAPH_NODE_TYPE_GRAPH) {
            CUgraph child;
            res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphChildGraphNodeGetGraph, nodes[i], &child);
            if (res == CUDA_SUCCESS) res = graph_exec_collect_frees(s, child);
        } else if (type == CU_GRAPH_NODE_TYPE_MEM_FREE) {
            CUdeviceptr ptr;
            res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphMemFreeNodeGetParams, nodes[i], &ptr);
            if (res != CUDA_SUCCESS) break;
            graph_exec_link *local;
            for (local = s->entries; local != NULL; local = local->next) {
                if (local->entry->ptr == ptr) break;
            }
            if (local != NULL) {
                if (!local->is_free) local->has_free = 1;
                continue;
            }
            for (graph_charge_entry *e = graph_charges; e != NULL; e = e->next) {
                if (e->ptr != ptr) continue;
                res = graph_exec_link_entry(s, e, 1);
                break;
            }
        }
    }
    free(nodes);
    return res;
}

/** Reserve combined pending demand before moving a child into its parent. */
int graph_child_begin(CUgraph parent, CUgraph child) {
    graph_lock();
    graph_refresh();
    graph_update_cache();
    uint64_t parent_root = graph_root_id(parent), child_root = graph_root_id(child);
    for (int dev = 0; dev < CUDA_DEVICE_MAX_COUNT; dev++) {
        size_t total = graph_pending_total(parent_root, dev);
        if (parent_root != child_root) total += graph_pending_total(child_root, dev);
        if (total > graph_pending_peak[dev]) graph_pending_peak[dev] = total;
    }
    int ret = graph_rebalance(1);
    if (ret != CUDA_SUCCESS) {
        graph_pending_dirty = (1u << CUDA_DEVICE_MAX_COUNT) - 1;
        graph_rebalance(0);
        graph_unlock();
    }
    return ret;
}

/** Commit child ownership or restore the reservation after native failure. */
void graph_child_end(CUgraph parent, CUgraph child, CUresult result) {
    uint64_t root = graph_root_id(parent);
    for (graph_group *g = graph_groups; g != NULL; g = g->next) {
        if (result == CUDA_SUCCESS && g->owner == child) {
            if (root == 0) root = ++graph_root_serial;
            g->owner = parent;
            g->root = root;
        }
    }
    graph_pending_dirty = (1u << CUDA_DEVICE_MAX_COUNT) - 1;
    graph_rebalance(0);
    graph_unlock();
}

/** Cache graph demand and lifetime classifications before native executable instantiation. */
int graph_exec_prepare(CUgraph graph, graph_exec_state **out) {
    *out = NULL;
    if (graph == NULL) return 0;
    graph_lock();
    graph_group *group;
    if (graph_charges == NULL) {
        graph_unlock();
        return 0;
    }
    for (group = graph_groups; group != NULL; group = group->next) {
        if (group->owner == graph) break;
    }
    CUresult res = CUDA_ERROR_OUT_OF_MEMORY;
    graph_exec_state *s = calloc(1, sizeof(*s));
    if (s == NULL) goto fail;
    if (pthread_mutex_init(&s->submit_mutex, NULL) != 0) {
        free(s);
        s = NULL;
        goto fail;
    }
    s->group = group;
    if (group != NULL) group->refs++;
    for (graph_charge_entry *g = graph_charges; g != NULL; g = g->next) {
        if (g->graph == NULL || g->group->owner != graph) continue;
        if (graph_exec_link_entry(s, g, 0) != CUDA_SUCCESS) goto fail;
    }
    res = graph_exec_collect_frees(s, graph);
    if (res != CUDA_SUCCESS) goto fail;
    if (s->entries == NULL) {
        graph_group_put(group);
        pthread_mutex_destroy(&s->submit_mutex);
        free(s);
        graph_unlock();
        return CUDA_SUCCESS;
    }
    for (graph_exec_link *l = s->entries; l != NULL; l = l->next) {
        if (l->is_free || !l->has_free) {
            graph_exec_link **position = &s->updates;
            while (*position != NULL && (uintptr_t)(*position)->entry < (uintptr_t)l->entry)
                position = &(*position)->update_next;
            l->update_next = *position;
            *position = l;
            if (l->is_free) s->has_frees = 1;
        } else {
            s->temporary[l->entry->dev] += l->entry->size;
        }
    }
    s->next = graph_states;
    graph_states = s;
    *out = s;
    graph_unlock();
    return 0;
fail:
    if (s != NULL) {
        while (s->entries != NULL) {
            graph_exec_link *l = s->entries;
            s->entries = l->next;
            graph_entry_put(l->entry);
            free(l);
        }
        graph_group_put(group);
        pthread_mutex_destroy(&s->submit_mutex);
        free(s);
    }
    graph_unlock();
    return res;
}

/** Associate prepared accounting state with a successfully instantiated executable graph. */
void graph_exec_commit(graph_exec_state *s, CUgraphExec exec) {
    if (s == NULL) return;
    graph_lock();
    s->exec = exec;
    if (s->lineage == 0) s->lineage = ++graph_lineage_serial;
    graph_last_exec = s;
    graph_unlock();
}

/** Retain retired metadata until host submissions and GPU work finish. */
static void graph_exec_maybe_free(graph_exec_state *s) {
    if (!s->retired || s->users || s->pending || s->active) return;
    if (!s->entries_released) {
        s->entries_released = 1;
        s->updates = NULL;
        while (s->entries != NULL) {
            graph_exec_link *l = s->entries;
            graph_charge_entry *e = l->entry;
            s->entries = l->next;
            if (l->uploaded) {
                e->uploaded--;
                graph_entry_update(e);
            }
            free(l);
            graph_entry_put(e);
        }
    }
    if (s->done != NULL) CUDA_OVERRIDE_CALL(cuda_library_entry, cuEventDestroy_v2, s->done);
    if (s->prepared_event != NULL)
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuEventDestroy_v2, s->prepared_event);
    if (s->free_event != NULL) CUDA_OVERRIDE_CALL(cuda_library_entry, cuEventDestroy_v2, s->free_event);
    if (s->prepared_free_event != NULL)
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuEventDestroy_v2, s->prepared_free_event);
    graph_exec_state **pp = &graph_states;
    while (*pp != s) pp = &(*pp)->next;
    *pp = s->next;
    if (graph_last_exec == s) graph_last_exec = NULL;
    graph_group_put(s->group);
    pthread_mutex_destroy(&s->submit_mutex);
    free(s);
}

/** Retire an executable graph while preserving charges for outstanding work. */
static void graph_exec_retire(graph_exec_state *s) {
    s->retired = 1;
    if (graph_last_exec == s) graph_last_exec = NULL;
    graph_exec_maybe_free(s);
    graph_refresh();
    graph_rebalance(0);
}

/** Discard prepared executable-graph state while respecting outstanding references. */
void graph_exec_discard(graph_exec_state *s) {
    if (s == NULL) return;
    graph_lock();
    graph_exec_retire(s);
    graph_unlock();
}

/** Find a live executable graph, reusing the most recent lookup when possible. */
static graph_exec_state *graph_exec_find(CUgraphExec exec) {
    if (exec == NULL) return NULL;
    if (graph_last_exec != NULL && !graph_last_exec->retired && graph_last_exec->exec == exec)
        return graph_last_exec;
    for (graph_exec_state *s = graph_states; s != NULL; s = s->next) {
        if (!s->retired && s->exec == exec) {
            graph_last_exec = s;
            return s;
        }
    }
    return NULL;
}

/** Replace the accounting of an executable graph the driver updated to another graph. */
void graph_exec_updated(graph_exec_state *s, CUgraphExec exec) {
    graph_lock();
    graph_exec_state *old = graph_exec_find(exec);
    if (old != NULL) {
        /* An upload only made the old allocations resident; the update
         * releases them, and the old graph is no longer launched through
         * this executable graph. */
        for (graph_exec_link *l = old->updates; l != NULL; l = l->update_next) {
            graph_charge_entry *e = l->entry;
            if (!l->uploaded) continue;
            l->uploaded = 0;
            e->uploaded--;
            graph_entry_update(e);
        }
        if (s != NULL) s->lineage = old->lineage;
        graph_exec_retire(old);
    }
    if (s != NULL) {
        s->exec = exec;
        if (s->lineage == 0) s->lineage = ++graph_lineage_serial;
        graph_last_exec = s;
        graph_active_dirty = 1;
    }
    graph_refresh();
    graph_rebalance(0);
    graph_unlock();
}

/** Retire accounting state after native executable-graph destruction succeeds. */
void graph_exec_destroyed(CUgraphExec exec) {
    graph_lock();
    graph_exec_state *s = graph_exec_find(exec);
    if (s != NULL) graph_exec_retire(s);
    graph_unlock();
}

/** Create a completion event in the submission context and restore the caller's context. */
static CUresult graph_new_event(CUcontext ctx, CUevent *event) {
    CUcontext current, popped;
    *event = NULL;
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetCurrent, &current);
    if (res != CUDA_SUCCESS) return res;
    if (current != ctx) {
        res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxPushCurrent_v2, ctx);
        if (res != CUDA_SUCCESS) return res;
    }
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuEventCreate, event, CU_EVENT_DISABLE_TIMING);
    if (res != CUDA_SUCCESS) *event = NULL;
    if (current != ctx) {
        CUresult pop = CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxPopCurrent_v2, &popped);
        if (res == CUDA_SUCCESS && pop != CUDA_SUCCESS) {
            CUDA_OVERRIDE_CALL(cuda_library_entry, cuEventDestroy_v2, *event);
            *event = NULL;
            res = pop;
        }
    }
    return res;
}

/** Report whether an executable graph contains temporary allocations. */
static int graph_has_temporary(graph_exec_state *s) {
    for (int dev = 0; dev < CUDA_DEVICE_MAX_COUNT; dev++) {
        if (s->temporary[dev] != 0) return 1;
    }
    return 0;
}

/** Snapshot external frees and protect persistent allocations during native submission. */
static void graph_prepare_entries(graph_exec_state *s) {
    for (graph_exec_link *l = s->updates; l != NULL; l = l->update_next) {
        graph_charge_entry *e = l->entry;
        if (l->is_free) {
            if (s->upload) continue;
            l->saved_freed = l->freed;
            l->saved_generation = l->generation;
            l->saved_free_done = l->free_done;
            l->freed = e->freed;
            l->generation = e->generation;
            l->free_done = 0;
        } else {
            l->freed = e->freed;
            e->launching++;
            graph_entry_update(e);
        }
    }
}

/** Restore entry state when submission admission or the native operation fails. */
static void graph_cancel_entries(graph_exec_state *s) {
    for (graph_exec_link *l = s->updates; l != NULL; l = l->update_next) {
        if (l->is_free) {
            if (s->upload) continue;
            l->freed = l->saved_freed;
            l->generation = l->saved_generation;
            l->free_done = l->saved_free_done;
        } else {
            graph_charge_entry *e = l->entry;
            e->launching--;
            /* Its capture ended and this launch never ran. */
            if (e->aborted && !e->launched && !e->launching && e->freed == 0) e->freed++;
            graph_entry_update(e);
        }
    }
}

/** Reserve quota and completion tracking for a pending graph submission. */
static int graph_exec_reserve_locked(graph_exec_state *s, CUstream stream, int upload) {
    int temporary = graph_has_temporary(s) || s->has_frees;
    graph_stream_key key = {0};
    if (temporary) {
        CUresult res = graph_stream_info(stream, &key);
        if (res != CUDA_SUCCESS) return res;
    }
    s->fast = s->launched && (!temporary ||
        (s->active && s->done != NULL && s->event_ctx == key.ctx && s->event_ctx_id == key.ctx_id &&
         graph_stream_equal(&s->key, &key)));
    if (!s->fast) graph_poll_active();
    s->was_active = s->active;
    s->saved_key = s->key;
    s->context_dead = 0;
    if (temporary && (s->done == NULL || s->event_ctx != key.ctx || s->event_ctx_id != key.ctx_id)) {
        CUresult res = graph_new_event(key.ctx, &s->prepared_event);
        if (res != CUDA_SUCCESS) return res;
    }
    if (!upload && s->has_frees && (s->free_event == NULL ||
        s->free_event_ctx != key.ctx || s->free_event_ctx_id != key.ctx_id)) {
        CUresult res = graph_new_event(key.ctx, &s->prepared_free_event);
        if (res != CUDA_SUCCESS) {
            if (s->prepared_event != NULL) {
                CUDA_OVERRIDE_CALL(cuda_library_entry, cuEventDestroy_v2, s->prepared_event);
                s->prepared_event = NULL;
            }
            return res;
        }
    }
    s->upload = upload;
    s->pending = 1;
    graph_prepare_entries(s);
    if (s->fast) return 0;
    if (temporary) {
        if (s->was_active && !graph_stream_equal(&s->key, &key)) key.known = 0;
        s->key = key;
        graph_active_add(s);
        graph_active_dirty = 1;
    }
    graph_refresh_pool(0);
    int ret = graph_rebalance(1);
    if (ret != 0) {
        graph_cancel_entries(s);
        if (!s->was_active) graph_active_remove(s);
        s->key = s->saved_key;
        graph_active_dirty = 1;
        s->pending = 0;
        if (s->prepared_event != NULL) {
            CUDA_OVERRIDE_CALL(cuda_library_entry, cuEventDestroy_v2, s->prepared_event);
            s->prepared_event = NULL;
        }
        if (s->prepared_free_event != NULL) {
            CUDA_OVERRIDE_CALL(cuda_library_entry, cuEventDestroy_v2, s->prepared_free_event);
            s->prepared_free_event = NULL;
        }
        graph_rebalance(0);
    }
    return ret;
}

/** Drop a host reference and reclaim retired executable-graph state when possible. */
static void graph_exec_put_user(graph_exec_state *s) {
    graph_lock();
    s->users--;
    if (s->retired) {
        graph_exec_maybe_free(s);
        graph_refresh();
        graph_rebalance(0);
    }
    graph_unlock();
}

/** Release pointer locks after native submission state has been committed. */
static void graph_unlock_entries(graph_exec_state *s) {
    for (graph_exec_link *l = s->updates; l != NULL; l = l->update_next)
        pthread_mutex_unlock(&l->entry->lifetime_mutex);
}

/** Serialize submissions without holding the global graph lock while waiting. */
static int graph_exec_lock_and_reserve(graph_exec_state *s, CUstream stream, int upload) {
    pthread_mutex_lock(&s->submit_mutex);
    for (graph_exec_link *l = s->updates; l != NULL; l = l->update_next)
        pthread_mutex_lock(&l->entry->lifetime_mutex);
    graph_lock();
    int ret = s->retired ? CUDA_ERROR_INVALID_HANDLE : graph_exec_reserve_locked(s, stream, upload);
    graph_unlock();
    if (ret != 0) {
        graph_unlock_entries(s);
        pthread_mutex_unlock(&s->submit_mutex);
        graph_exec_put_user(s);
    }
    return ret;
}

/** Hold an executable-graph reference and reserve its submission quota. */
int graph_exec_reserve(graph_exec_state *s, CUstream stream, int upload) {
    if (s == NULL) return 0;
    graph_lock();
    s->users++;
    graph_unlock();
    return graph_exec_lock_and_reserve(s, stream, upload);
}

/** Find an executable graph and reserve its next submission before native execution. */
int graph_exec_begin(CUgraphExec exec, CUstream stream, int upload, graph_exec_state **out) {
    *out = NULL;
    graph_lock();
    graph_exec_state *s = graph_exec_find(exec);
    if (s != NULL) s->users++;
    graph_unlock();
    if (s == NULL) return 0;
    int ret = graph_exec_lock_and_reserve(s, stream, upload);
    if (ret == 0) *out = s;
    return ret;
}

/** Commit or roll back submission charges and update GPU completion tracking. */
void graph_exec_end(graph_exec_state *s, CUstream stream, CUresult result) {
    if (s == NULL) return;
    graph_lock();
    /* Count submissions after native return so synchronization snapshots exclude pending calls. */
    if (result == CUDA_SUCCESS) s->submitted = ++graph_submit_serial;
    if (result == CUDA_SUCCESS) {
        s->launched = 1;
        for (graph_exec_link *l = s->updates; l != NULL; l = l->update_next) {
            if (l->is_free) continue;
            graph_charge_entry *e = l->entry;
            e->launching--;
            graph_submitted[e->dev] = 1;
            if (l->freed == e->freed) {
                if (!s->upload) {
                    e->launched = 1;
                    e->generation++;
                    /* From here the output lives until it is freed. */
                    if (l->uploaded) {
                        l->uploaded = 0;
                        e->uploaded--;
                    }
                } else if (!l->uploaded && !e->launched) {
                    /* Uploaded backing is pool memory, not a live output:
                     * it goes with the executable unless a launch runs. */
                    l->uploaded = 1;
                    e->uploaded++;
                }
            } else {
                s->launched = 0;
            }
            graph_entry_update(e);
        }
        if (!s->fast) {
            for (int dev = 0; dev < CUDA_DEVICE_MAX_COUNT; dev++) {
                if (s->temporary[dev] != 0) graph_submitted[dev] = 1;
            }
        }
    } else {
        graph_cancel_entries(s);
    }
    if (result == CUDA_SUCCESS && (graph_has_temporary(s) || s->has_frees)) {
        if (!s->context_dead) {
            CUevent event = s->prepared_event != NULL ? s->prepared_event : s->done;
            CUresult recorded = CUDA_OVERRIDE_CALL(cuda_library_entry, cuEventRecord, event, stream);
            if (s->prepared_event != NULL) {
                /* Avoid destroying an event handle reused by the new context. */
                if (s->done != NULL && s->done != s->prepared_event)
                    CUDA_OVERRIDE_CALL(cuda_library_entry, cuEventDestroy_v2, s->done);
                s->done = s->prepared_event;
                s->prepared_event = NULL;
                s->event_ctx = s->key.ctx;
                s->event_ctx_id = s->key.ctx_id;
            }
            s->recorded = recorded == CUDA_SUCCESS;
            if (!s->recorded) LOG_WARN("Cannot record graph completion; keeping its memory charge");
            if (!s->upload && s->has_frees) {
                CUevent free_event = s->prepared_free_event != NULL ? s->prepared_free_event : s->free_event;
                s->free_recorded = CUDA_OVERRIDE_CALL(cuda_library_entry, cuEventRecord,
                    free_event, stream) == CUDA_SUCCESS;
                if (s->prepared_free_event != NULL) {
                    if (s->free_event != NULL && s->free_event != s->prepared_free_event)
                        CUDA_OVERRIDE_CALL(cuda_library_entry, cuEventDestroy_v2, s->free_event);
                    s->free_event = s->prepared_free_event;
                    s->prepared_free_event = NULL;
                    s->free_event_ctx = s->key.ctx;
                    s->free_event_ctx_id = s->key.ctx_id;
                }
                s->free_key = s->key;
                s->free_submitted = s->submitted;
            }
        } else {
            graph_active_remove(s);
        }
    } else if (result != CUDA_SUCCESS) {
        if (!s->was_active || (s->context_dead && s->done == NULL)) graph_active_remove(s);
        s->key = s->saved_key;
        graph_active_dirty = 1;
        if (s->prepared_event != NULL) {
            CUDA_OVERRIDE_CALL(cuda_library_entry, cuEventDestroy_v2, s->prepared_event);
            s->prepared_event = NULL;
        }
        if (s->prepared_free_event != NULL) {
            CUDA_OVERRIDE_CALL(cuda_library_entry, cuEventDestroy_v2, s->prepared_free_event);
            s->prepared_free_event = NULL;
        }
    }
    s->pending = 0;
    if (!s->fast) {
        graph_refresh_pool(0);
        graph_rebalance(0);
    }
    graph_unlock();
    graph_unlock_entries(s);
    pthread_mutex_unlock(&s->submit_mutex);
    graph_exec_put_user(s);
}

/** Return the native context generation when the driver supports it. */
cuuint64_t graph_context_id(CUcontext ctx) {
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuCtxGetId) == NULL) return 0;
    cuuint64_t id;
    if (CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetId, ctx, &id) != CUDA_SUCCESS)
        return UINT64_MAX;
    return id;
}

/** Account confirmed external frees before context teardown invalidates their events. */
void graph_context_prepare_destroy(CUcontext ctx, cuuint64_t id) {
    if (ctx == NULL) return;
    graph_lock();
    for (graph_exec_state *s = graph_states; s != NULL; s = s->next) {
        if (!s->pending && s->free_event_ctx == ctx && s->free_event_ctx_id == id)
            graph_complete_frees(s, 0);
    }
    graph_rebalance(0);
    graph_unlock();
}

/** Retire charges and tracking associated with the destroyed context generation. */
void graph_context_destroyed(CUcontext ctx, cuuint64_t id) {
    if (ctx == NULL) return;
    graph_lock();
    for (capture_link **pp = &capture_links; *pp != NULL;) {
        capture_link *l = *pp;
        if (l->ctx == ctx && l->ctx_id == id) {
            /* Destroying the context ends its captures and frees their graphs. */
            graph_capture_drop_locked(l->id, 1);
            *pp = l->next;
            free(l);
        } else {
            pp = &l->next;
        }
    }
    /* Memory kept after its capture ended goes with the context. */
    for (graph_charge_entry *g = graph_charges, *n; g != NULL; g = n) {
        n = g->next;
        if (!g->aborted || g->ctx != ctx || g->ctx_id != id) continue;
        g->aborted = 0;
        g->launched = 0;
        g->freed++;
        graph_entry_update(g);
        if (g->refs == 0 && g->launching == 0) graph_drop_entry(g);
    }
    for (graph_exec_state *s = graph_states, *next; s != NULL; s = next) {
        next = s->next;
        if (s->event_ctx == ctx && s->event_ctx_id == id) {
            s->done = NULL;
            s->event_ctx = NULL;
            s->recorded = 0;
            if (!s->pending) graph_active_remove(s);
        }
        if (s->free_event_ctx == ctx && s->free_event_ctx_id == id) {
            s->free_event = NULL;
            s->free_event_ctx = NULL;
            s->free_recorded = 0;
        }
        if (s->key.ctx == ctx && s->key.ctx_id == id) {
            s->context_dead = 1;
            s->prepared_event = NULL;
            s->prepared_free_event = NULL;
            if (!s->pending) graph_active_remove(s);
        }
        graph_exec_maybe_free(s);
    }
    for (int dev = 0; dev < CUDA_DEVICE_MAX_COUNT; dev++) {
        if (graph_primary_ctx[dev] == ctx && graph_primary_ctx_id[dev] == id)
            graph_primary_ctx[dev] = NULL;
    }
    graph_refresh();
    graph_rebalance(0);
    graph_unlock();
}

/** Remember the primary context and its generation for a device. */
void graph_primary_context(CUdevice dev, CUcontext ctx) {
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) return;
    cuuint64_t id = graph_context_id(ctx);
    graph_lock();
    graph_primary_ctx[dev] = ctx;
    graph_primary_ctx_id[dev] = id;
    graph_unlock();
}

/** Preserve completed frees before primary-context release or reset. */
void graph_primary_context_prepare_release(CUdevice dev) {
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) return;
    graph_lock();
    CUcontext ctx = graph_primary_ctx[dev];
    cuuint64_t id = graph_primary_ctx_id[dev];
    graph_unlock();
    graph_context_prepare_destroy(ctx, id);
}

/** Retire primary-context accounting after release or reset. */
void graph_primary_context_released(CUdevice dev, int reset) {
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) return;
    graph_lock();
    CUcontext ctx = graph_primary_ctx[dev];
    cuuint64_t id = graph_primary_ctx_id[dev];
    graph_unlock();
    graph_context_destroyed(ctx, id);
    if (reset && ctx != NULL) graph_primary_context(dev, ctx);
}

/** Serialize stream destruction and identity retirement against graph submission lookup.
 * mutex is held too, so a capture ending natively is owned by its graph first. */
CUresult graph_stream_destroy(CUstream stream) {
    pthread_mutex_lock(&mutex);
    graph_lock();
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuStreamDestroy_v2, stream);
    if (res == CUDA_SUCCESS && stream != NULL && stream != CU_STREAM_LEGACY &&
        stream != CU_STREAM_PER_THREAD) {
        /* Destroying a capturing stream ends the capture without a graph. */
        for (capture_link **pp = &capture_links; *pp != NULL;) {
            capture_link *l = *pp;
            if (l->stream == stream) {
                graph_capture_drop_locked(l->id, 0);
                *pp = l->next;
                free(l);
            } else {
                pp = &l->next;
            }
        }
        uint64_t epoch = ++graph_stream_epoch;
        for (graph_exec_state *s = graph_active; s != NULL; s = s->active_next) {
            if (!s->key.native_id && s->key.stream == stream && s->key.epoch == 0) {
                s->key.epoch = epoch;
                graph_active_dirty = 1;
            }
            if (s->pending && !s->saved_key.native_id && s->saved_key.stream == stream &&
                s->saved_key.epoch == 0) s->saved_key.epoch = epoch;
            if (!s->free_key.native_id && s->free_key.stream == stream && s->free_key.epoch == 0)
                s->free_key.epoch = epoch;
        }
        graph_rebalance(0);
    }
    graph_unlock();
    pthread_mutex_unlock(&mutex);
    return res;
}

uint64_t graph_sync_begin(void) {
    graph_lock();
    uint64_t submitted = graph_submit_serial;
    graph_unlock();
    return submitted;
}

/** Release completed graph charges covered by the synchronization snapshot. */
void graph_synchronized(CUcontext ctx, CUstream stream, int whole_context,
                        uint64_t submitted) {
    graph_lock();
    graph_stream_key key = {0};
    cuuint64_t id = whole_context ? graph_context_id(ctx) : 0;
    if (!whole_context && graph_stream_info(stream, &key) != CUDA_SUCCESS) {
        graph_unlock();
        return;
    }
    for (graph_exec_state *s = graph_active, *next; s != NULL; s = next) {
        next = s->active_next;
        graph_stream_key target = s->key;
        target.known = 1;
        int matches = whole_context ? s->key.ctx == ctx && s->key.ctx_id == id
                                    : graph_stream_equal(&target, &key);
        /* Preserve submissions newer than the synchronization snapshot. */
        if (!s->pending) {
            int frees_covered = s->free_submitted <= submitted && (whole_context ?
                s->free_key.ctx == ctx && s->free_key.ctx_id == id : graph_stream_equal(&s->free_key, &key));
            int frees_done = graph_complete_frees(s, frees_covered);
            if (matches && s->submitted <= submitted && frees_done) graph_active_remove(s);
        }
        graph_exec_maybe_free(s);
    }
    graph_refresh();
    graph_rebalance(0);
    graph_unlock();
}

/** Release invalidated allocations across all participating streams. */
void graph_capture_end(cuuint64_t capid, CUgraph graph) {
    graph_lock();
    for (graph_charge_entry *g = graph_charges, *n; g != NULL; g = n) {
        n = g->next;
        if (!g->capturing) continue;
        if (graph != NULL && g->graph == graph) {
            g->capturing = 0;  /* ended well, now owned by the graph */
        }
    }
    if (graph == NULL) graph_capture_drop_locked(capid, 0);
    graph_refresh();
    graph_rebalance(0);
    graph_unlock();
}

/** Retain persistent allocations until their pointers are freed. */
void graph_release(CUgraph graph) {
    graph_lock();
    for (graph_charge_entry *g = graph_charges, *n; g != NULL; g = n) {
        n = g->next;
        if (g->graph != graph && g->group->owner != graph) continue;
        g->graph = NULL;
        /* Memory of a graph that never ran was never allocated. */
        if (!g->launched && g->refs == 0) graph_drop_entry(g);
    }
    for (graph_group *group = graph_groups; group != NULL; group = group->next) {
        if (group->owner == graph) {
            group->graph = NULL;
            group->owner = NULL;
        }
    }
    graph_refresh();
    graph_rebalance(0);
    graph_unlock();
}

struct mem_pool_device_entry {
    CUmemoryPool pool;
    int is_device;
    CUdevice dev;
    struct mem_pool_device_entry *next;
};

static mem_pool_device_entry *mem_pool_devices;
static pthread_mutex_t mem_pool_devices_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t mem_pool_devices_atfork_once = PTHREAD_ONCE_INIT;

static void reset_mem_pool_devices_after_fork(void) {
    mem_pool_devices_mutex = (pthread_mutex_t)PTHREAD_MUTEX_INITIALIZER;
    while (mem_pool_devices != NULL) {
        mem_pool_device_entry *next = mem_pool_devices->next;
        free(mem_pool_devices);
        mem_pool_devices = next;
    }
}

static void register_mem_pool_devices_atfork(void) {
    pthread_atfork(NULL, NULL, reset_mem_pool_devices_after_fork);
}

static void lock_mem_pool_devices(void) {
    pthread_once(&mem_pool_devices_atfork_once, register_mem_pool_devices_atfork);
    pthread_mutex_lock(&mem_pool_devices_mutex);
}

mem_pool_device_entry *mem_pool_prepare_device(CUdevice dev) {
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        return NULL;
    }
    mem_pool_device_entry *entry = malloc(sizeof(*entry));
    if (entry == NULL) {
        return NULL;
    }
    entry->pool = NULL;
    entry->is_device = 1;
    entry->dev = dev;
    entry->next = NULL;
    return entry;
}

mem_pool_device_entry *mem_pool_prepare_host(void) {
    mem_pool_device_entry *entry = malloc(sizeof(*entry));
    if (entry == NULL) {
        return NULL;
    }
    entry->pool = NULL;
    entry->is_device = 0;
    entry->dev = -1;
    entry->next = NULL;
    return entry;
}

void mem_pool_commit_device(mem_pool_device_entry *entry, CUmemoryPool pool) {
    if (entry == NULL) {
        return;
    }
    if (pool == NULL) {
        free(entry);
        return;
    }
    lock_mem_pool_devices();
    for (mem_pool_device_entry *cur = mem_pool_devices; cur != NULL; cur = cur->next) {
        if (cur->pool == pool) {
            cur->is_device = entry->is_device;
            cur->dev = entry->dev;
            pthread_mutex_unlock(&mem_pool_devices_mutex);
            free(entry);
            return;
        }
    }
    entry->pool = pool;
    entry->next = mem_pool_devices;
    mem_pool_devices = entry;
    pthread_mutex_unlock(&mem_pool_devices_mutex);
}

void mem_pool_forget(CUmemoryPool pool) {
    if (pool == NULL) {
        return;
    }
    lock_mem_pool_devices();
    mem_pool_device_entry **pp = &mem_pool_devices;
    while (*pp != NULL) {
        if ((*pp)->pool == pool) {
            mem_pool_device_entry *victim = *pp;
            *pp = victim->next;
            free(victim);
            break;
        }
        pp = &(*pp)->next;
    }
    pthread_mutex_unlock(&mem_pool_devices_mutex);
}

static int mem_pool_lookup_device(CUmemoryPool pool, int *is_device, CUdevice *dev) {
    if (pool == NULL || is_device == NULL || dev == NULL) {
        return 0;
    }
    lock_mem_pool_devices();
    for (mem_pool_device_entry *cur = mem_pool_devices; cur != NULL; cur = cur->next) {
        if (cur->pool == pool) {
            *is_device = cur->is_device;
            *dev = cur->dev;
            pthread_mutex_unlock(&mem_pool_devices_mutex);
            return 1;
        }
    }
    pthread_mutex_unlock(&mem_pool_devices_mutex);
    return 0;
}

static CUresult free_untracked_async_entry(allocated_list_entry *e,
                                          CUstream hStream, int free_device_ptr) {
    CUresult free_res = CUDA_SUCCESS;
    if (free_device_ptr) {
        uint64_t ptr_val = e->entry->address;
        if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemFreeAsync) == NULL) {
            free_res = CUDA_ERROR_NOT_SUPPORTED;
            LOG_WARN("async alloc rollback: cuMemFreeAsync unavailable, ptr=%" PRIx64 " may remain live",
                     ptr_val);
        } else {
            free_res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemFreeAsync,
                                          e->entry->address, hStream);
            if (free_res != CUDA_SUCCESS) {
                LOG_WARN("async alloc rollback: cuMemFreeAsync failed (res=%d) for ptr=%" PRIx64,
                         free_res, ptr_val);
            }
        }
    }
    free(e->entry);
    free(e);
    return free_res;
}

typedef struct async_pool_limit_entry {
    CUdevice dev;
    CUmemoryPool pool;
    size_t charged;      /* what the device is charged for this pool */
    size_t live;         /* bytes of its tracked chunks not yet freed */
    size_t live_chunks;
    int destroyed;       /* the pool is gone: it is not queried again, and its
                          * live chunks hold memory that no pool reports */
    struct async_pool_limit_entry *next;
} async_pool_limit_entry;

/* Pools each device has allocated from, kept after their last free while
 * they may still cache backing. Guarded by mutex. */
#define POOL_SNAPSHOT_MAX 32
static CUmemoryPool seen_pools[CUDA_DEVICE_MAX_COUNT][POOL_SNAPSHOT_MAX];
static size_t seen_pool_count[CUDA_DEVICE_MAX_COUNT];

static void seen_pool_add(CUdevice dev, CUmemoryPool pool) {
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        return;
    }
    for (size_t i = 0; i < seen_pool_count[dev]; i++) {
        if (seen_pools[dev][i] == pool) {
            return;
        }
    }
    if (seen_pool_count[dev] < POOL_SNAPSHOT_MAX) {
        seen_pools[dev][seen_pool_count[dev]++] = pool;
    }
    if (seen_pool_count[dev] == POOL_SNAPSHOT_MAX) {
        __atomic_store_n(&mod_graph_pools_unread, 1, __ATOMIC_RELAXED);
    }
}

static void seen_pool_remove(CUmemoryPool pool) {
    for (int dev = 0; dev < CUDA_DEVICE_MAX_COUNT; dev++) {
        for (size_t i = 0; i < seen_pool_count[dev]; i++) {
            if (seen_pools[dev][i] == pool) {
                seen_pools[dev][i] = seen_pools[dev][--seen_pool_count[dev]];
                break;
            }
        }
    }
}

/*
 * Per-(device, pool) async high-water accounting, and device_allocasync's
 * limit. Guarded by async_pool_mutex, which is taken inside mutex when both
 * are held: a quota reservation trims pools with mutex held or not.
 */
static async_pool_limit_entry *async_pool_limits;
static pthread_mutex_t async_pool_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t async_pool_limits_atfork_once = PTHREAD_ONCE_INIT;

static void reset_async_pool_limits_after_fork(void) {
    memset(seen_pool_count, 0, sizeof(seen_pool_count));
    async_pool_mutex = (pthread_mutex_t)PTHREAD_MUTEX_INITIALIZER;
    while (async_pool_limits != NULL) {
        async_pool_limit_entry *next = async_pool_limits->next;
        free(async_pool_limits);
        async_pool_limits = next;
    }
}

static void register_async_pool_limits_atfork(void) {
    pthread_atfork(NULL, NULL, reset_async_pool_limits_after_fork);
}

static async_pool_limit_entry *async_pool_limit_acquire(
    CUdevice dev, CUmemoryPool pool, async_pool_limit_entry *spare) {
    pthread_once(&async_pool_limits_atfork_once, register_async_pool_limits_atfork);
    for (async_pool_limit_entry *cur = async_pool_limits; cur != NULL; cur = cur->next) {
        if (cur->dev == dev && cur->pool == pool) {
            free(spare);
            return cur;
        }
    }
    spare->dev = dev;
    spare->pool = pool;
    spare->charged = 0;
    spare->live = 0;
    spare->live_chunks = 0;
    spare->destroyed = 0;
    spare->next = async_pool_limits;
    async_pool_limits = spare;
    return spare;
}

/*
 * What a pool keeps on the GPU, freed memory included. The release threshold
 * is no cap: the driver releases only at a synchronization, and never a chunk
 * that still holds a live allocation. SIZE_MAX when the driver cannot say,
 * which keeps the charge. Read in relaxed capture mode, as a read during another
 * thread's global capture breaks it.
 */
static size_t async_pool_retained(CUmemoryPool pool) {
    cuuint64_t reserved = 0;
    CUstreamCaptureMode mode;
    int ok;

    if (pool == NULL) {
        return 0;
    }
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemPoolGetAttribute) == NULL) {
        return SIZE_MAX;
    }
    int relaxed = graph_query_begin(&mode);
    ok = CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemPoolGetAttribute, pool,
                            CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT, &reserved) == CUDA_SUCCESS;
    if (relaxed) graph_query_end(mode);
    if (!ok) {
        return SIZE_MAX;
    }
    return reserved > SIZE_MAX ? SIZE_MAX : (size_t)reserved;
}

/*
 * Lowers a pool's charge to what it still holds on the GPU: its live chunks,
 * or what it retains if that is more. The charge is never raised here.
 * Returns the amount to refund. Call with async_pool_mutex held, and read
 * retained under it, so an allocation cannot grow the pool in between.
 */
static size_t async_pool_limit_settle(async_pool_limit_entry *ps, size_t retained) {
    size_t keep = ps->live > retained ? ps->live : retained;
    size_t refund;

    if (keep >= ps->charged) {
        return 0;
    }
    refund = ps->charged - keep;
    ps->charged = keep;
    return refund;
}

/* Removes a freed chunk of size bytes from its pool and returns the amount to
 * refund: all of it for a chunk no pool accounts for. What the pool retains
 * is read only with query set (not while the freeing stream captures). */
static size_t async_pool_limit_release(CUdevice dev, CUmemoryPool pool, size_t size,
                                       int query) {
    size_t refund = size;

    pthread_mutex_lock(&async_pool_mutex);
    async_pool_limit_entry **pp = &async_pool_limits;
    while (*pp != NULL) {
        async_pool_limit_entry *cur = *pp;
        if (cur->dev == dev && cur->pool == pool) {
            size_t retained = query && !cur->destroyed ? async_pool_retained(pool) : 0;
            cur->live = cur->live >= size ? cur->live - size : 0;
            if (cur->live_chunks > 0) {
                cur->live_chunks--;
            }
            /* A free refunds at most its own chunk: memory the pool keeps
             * past a lowered threshold until the next synchronization stays
             * charged until a trim or a later look sees it released. */
            if (cur->charged > size && retained < cur->charged - size) {
                retained = cur->charged - size;
            }
            refund = async_pool_limit_settle(cur, retained);
            if (cur->live_chunks == 0 && cur->charged == 0) {
                *pp = cur->next;
                free(cur);
            }
            break;
        }
        pp = &(*pp)->next;
    }
    device_allocasync->limit -= refund;
    pthread_mutex_unlock(&async_pool_mutex);
    return refund;
}

/*
 * Refunds what a pool no longer retains after a trim, a lower release
 * threshold, or its destruction (destroyed: it retains nothing). A NULL pool
 * refreshes every pool that keeps freed memory, after a synchronization.
 * Entries with no live chunk and no charge left are dropped.
 */
static void async_pool_limit_refresh(CUmemoryPool pool, int destroyed) {
    size_t refund[CUDA_DEVICE_MAX_COUNT] = {0};

    if (__atomic_load_n(&async_pool_limits, __ATOMIC_RELAXED) == NULL) {
        return;
    }
    /* The charge dropped here must reach the shared region. */
    no_cancel_enter();
    pthread_mutex_lock(&async_pool_mutex);
    async_pool_limit_entry **pp = &async_pool_limits;
    while (*pp != NULL) {
        async_pool_limit_entry *cur = *pp;
        if (pool == NULL ? !cur->destroyed && cur->charged > cur->live : cur->pool == pool) {
            size_t amount = async_pool_limit_settle(
                cur, destroyed ? 0 : async_pool_retained(cur->pool));

            cur->destroyed |= destroyed;

            if (amount > 0) {
                device_allocasync->limit -= amount;
                if (cur->dev >= 0 && cur->dev < CUDA_DEVICE_MAX_COUNT) {
                    refund[cur->dev] += amount;
                }
            }
            if (cur->live_chunks == 0 && cur->charged == 0) {
                *pp = cur->next;
                free(cur);
                continue;
            }
        }
        pp = &(*pp)->next;
    }
    pthread_mutex_unlock(&async_pool_mutex);
    for (int dev = 0; dev < CUDA_DEVICE_MAX_COUNT; dev++) {
        if (refund[dev] > 0) {
            release_device_memory(dev, refund[dev]);
        }
    }
    no_cancel_leave();
}

void async_pool_limit_trimmed(CUmemoryPool pool) {
    if (pool != NULL) async_pool_limit_refresh(pool, 0);
}

void async_pool_limit_forget(CUmemoryPool pool) {
    if (pool != NULL) {
        seen_pool_remove(pool);  /* mutex is held */
        async_pool_limit_refresh(pool, 1);
    }
}

void async_pool_limit_synced(void) {
    async_pool_limit_refresh(NULL, 0);
}

/*
 * Before a reservation is refused, trims the pools on dev that keep freed
 * memory and refunds what they released. Returns nonzero if anything was
 * refunded, so the caller tries again.
 */
static int async_pool_reclaim(int dev) {
    size_t refund = 0;

    if (__atomic_load_n(&async_pool_limits, __ATOMIC_RELAXED) == NULL ||
        CUDA_FIND_ENTRY(cuda_library_entry, cuMemPoolTrimTo) == NULL) {
        return 0;
    }
    if (dev == -1 && cuCtxGetDevice(&dev) != CUDA_SUCCESS) return 0;
    no_cancel_enter();
    pthread_mutex_lock(&async_pool_mutex);
    for (async_pool_limit_entry *cur = async_pool_limits; cur != NULL; cur = cur->next) {
        if (cur->dev != dev || cur->charged <= cur->live) {
            continue;
        }
        CUstreamCaptureMode mode;
        int relaxed = graph_query_begin(&mode);
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemPoolTrimTo, cur->pool, 0);
        if (relaxed) graph_query_end(mode);
        size_t amount = async_pool_limit_settle(cur, async_pool_retained(cur->pool));
        device_allocasync->limit -= amount;
        refund += amount;
    }
    pthread_mutex_unlock(&async_pool_mutex);
    if (refund > 0) {
        release_device_memory(dev, refund);
    }
    no_cancel_leave();
    return refund > 0;
}

/* Freed memory pool keeps charged on dev: what an allocation from it may
 * reuse without growing it. */
static size_t async_pool_idle(CUdevice dev, CUmemoryPool pool) {
    size_t idle = 0;

    pthread_mutex_lock(&async_pool_mutex);
    for (async_pool_limit_entry *cur = async_pool_limits; cur != NULL; cur = cur->next) {
        if (cur->dev == dev && cur->pool == pool && cur->charged > cur->live) {
            idle = cur->charged - cur->live;
            break;
        }
    }
    pthread_mutex_unlock(&async_pool_mutex);
    return idle;
}

/*
 * Reserves size for an allocation from pool. If the quota is short, the
 * freed (and charged) memory the pool keeps can be reused, so only the rest
 * is reserved: account_async_chunk charges what the pool grows by and undoes
 * the allocation if that does not fit.
 */
static CUresult reserve_async_memory(CUdevice dev, CUmemoryPool pool, size_t size,
                                     size_t *reserved) {
    *reserved = size;
    if (reserve_device_memory_try(dev, size) == CUDA_SUCCESS) {
        return CUDA_SUCCESS;
    }
    size_t idle = pool != NULL ? async_pool_idle(dev, pool) : 0;
    if (idle > 0 && (idle >= size || reserve_device_memory_try(dev, size - idle) == CUDA_SUCCESS)) {
        *reserved = idle >= size ? 0 : size - idle;
        return CUDA_SUCCESS;
    }
    count_memory_refusal(dev);
    return CUDA_ERROR_OUT_OF_MEMORY;
}

/* What the stream-ordered pools and the graph pool of dev hold (backing) and
 * what is charged for them (charged). -1 when they cannot be read. */
int pool_memory_snapshot(CUdevice dev, int64_t *backing, int64_t *charged) {
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT ||
        CUDA_FIND_ENTRY(cuda_library_entry, cuMemPoolGetAttribute) == NULL ||
        CUDA_FIND_ENTRY(cuda_library_entry, cuDeviceGetGraphMemAttribute) == NULL) {
        return -1;
    }
    uint64_t held = 0, owed = 0;
    cuuint64_t v = 0;
    CUstreamCaptureMode mode;
    pthread_mutex_lock(&mutex);
    int readable = 1;
    graph_lock();
    for (capture_link *l = capture_links; l != NULL; l = l->next) {
        if (l->mode == CU_STREAM_CAPTURE_MODE_GLOBAL || l->thread == graph_thread_id) {
            readable = 0;
        }
    }
    owed = graph_charged[dev];
    graph_unlock();
    if (readable && graph_query_begin(&mode)) {
        /* A trim changes a charge and what its pool holds under it. */
        pthread_mutex_lock(&async_pool_mutex);
        for (async_pool_limit_entry *e = async_pool_limits; e != NULL; e = e->next) {
            readable = readable && (e->dev != dev || !e->destroyed);
            for (size_t i = 0; e->dev == dev && i < seen_pool_count[dev]; i++) {
                owed += seen_pools[dev][i] == e->pool ? e->charged : 0;
            }
        }
        for (size_t i = 0; i < seen_pool_count[dev] && readable; i++) {
            readable = CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemPoolGetAttribute, seen_pools[dev][i],
                                          CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT, &v) == CUDA_SUCCESS;
            held += v;
        }
        pthread_mutex_unlock(&async_pool_mutex);
        readable = readable &&
            CUDA_OVERRIDE_CALL(cuda_library_entry, cuDeviceGetGraphMemAttribute, dev,
                               CU_GRAPH_MEM_ATTR_RESERVED_MEM_CURRENT, &v) == CUDA_SUCCESS;
        held += v;
        graph_query_end(mode);
    } else {
        readable = 0;
    }
    pthread_mutex_unlock(&mutex);
    *backing = (int64_t)held;
    *charged = (int64_t)owed;
    return readable ? 0 : -1;
}

/* Track an allocated async chunk and account it against its (device, pool)'s
 * reserved high-water limit. Takes ownership of spare and the quota
 * reservation of reserved bytes. Call with mutex held. */
static int account_async_chunk(allocated_list_entry *e, size_t size, size_t reserved,
                               CUmemoryPool pool, CUstream hStream,
                               async_pool_limit_entry *spare) {
    cuuint64_t poollimit = 0;
    /* cuMemPoolGetAttribute is illegal while the stream is capturing and
     * invalidates the capture. The graph owns the memory: charge it to the
     * graph. The pointer is not kept in device_allocasync: its free is passed
     * through untracked, and graph_* releases the charge. */
    CUstreamCaptureStatus cap;
    cuuint64_t capid;
    CUgraph capgraph;
    graph_capture_info(hStream, &cap, &capid, &capgraph);
    if (cap != CU_STREAM_CAPTURE_STATUS_NONE) {
        free(spare);
        /* Graph accounting makes its own reservation. */
        release_device_memory(e->entry->dev, reserved);
        if (capgraph != NULL) {
            if (graph_record(capgraph, e->entry->dev, size, e->entry->address, capid) != 0) {
                free_untracked_async_entry(e, hStream, 1);
                return CUDA_ERROR_OUT_OF_MEMORY;
            }
        }
        free_untracked_async_entry(e, hStream, 0);
        return 0;
    }
    /* What the pool holds now, not its high watermark: after a trim the
     * watermark would charge memory reused from the pool again. */
    CUresult res = CUDA_FIND_ENTRY(cuda_library_entry, cuMemPoolGetAttribute) == NULL
        ? CUDA_ERROR_NOT_SUPPORTED
        : CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemPoolGetAttribute, pool,
                             CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT, &poollimit);
    if (res != CUDA_SUCCESS) {
        LOG_ERROR("cuMemPoolGetAttribute failed res=%d", res);
        CUdevice dev = e->entry->dev;
        free(spare);
        if (free_untracked_async_entry(e, hStream, 1) == CUDA_SUCCESS) {
            seen_pool_add(dev, pool);  /* may still cache the backing */
            release_device_memory(dev, reserved);
        }
        return res;
    }
    size_t allocsize = 0;
    pthread_mutex_lock(&async_pool_mutex);
    async_pool_limit_entry *ps = async_pool_limit_acquire(e->entry->dev, pool, spare);
    seen_pool_add(e->entry->dev, pool);
    ps->destroyed = 0;  /* allocated from, so a new pool with a reused handle */
    if (poollimit > ps->charged) {
        size_t delta = poollimit - ps->charged;
        allocsize = delta < size ? delta : size;
        ps->charged += allocsize;
        device_allocasync->limit += allocsize;
    }
    ps->live += size;
    ps->live_chunks++;
    pthread_mutex_unlock(&async_pool_mutex);
    e->entry->length = size;
    e->entry->pool = pool;
    LIST_ADD(device_allocasync, e);
    /* Pool reuse may require only part of the reservation: memory the pool
     * already holds is charged to it. */
    if (reserved > allocsize) {
        release_device_memory(e->entry->dev, reserved - allocsize);
    } else if (allocsize > reserved &&
               reserve_device_memory_impl(e->entry->dev, allocsize - reserved) != 0) {
        /* The pool grew instead of reusing what it keeps, past the quota.
         * The growth is on the GPU, so it is charged, and the chunk is freed
         * back to the pool, where a later reservation can trim it. */
        lock_shrreg();
        add_gpu_device_memory_usage(getpid(), e->entry->dev, allocsize - reserved, 2);
        unlock_shrreg();
        CUdevice dev = e->entry->dev;
        if (remove_chunk_async(device_allocasync, e->entry->address, hStream) != CUDA_SUCCESS) {
            /* It could not be freed: it stays tracked and charged, and goes
             * to the caller, who can free it, instead of leaking. */
            LOG_WARN("could not free a chunk past the quota on dev=%d; returning it", dev);
            return 0;
        }
        count_memory_refusal(dev);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    return 0;
}

/** Recover an unknown capture ID from the origin or a joined stream while capture is active. */
static CUresult graph_capture_observe(CUstream stream, cuuint64_t id, CUgraph graph) {
    if (stream != CU_STREAM_PER_THREAD && id != 0 && graph_capture_id_of(graph) == id) return CUDA_SUCCESS;
    cuuint64_t cached;
    uint64_t token;
    CUresult res = graph_capture_resolve(stream, &cached, &token);
    if (res != CUDA_SUCCESS || cached != 0 || id == 0) return res;
    graph_lock();
    for (capture_link *l = capture_links; l != NULL; l = l->next) {
        if (l->id != 0 || (token != 0 && l->token != token)) continue;
        if (token == 0) {
            if (l->stream == CU_STREAM_PER_THREAD) {
                CUcontext ctx;
                if (l->thread != graph_thread_id || l->ctx == NULL || l->ctx_id == UINT64_MAX ||
                    CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetCurrent, &ctx) != CUDA_SUCCESS ||
                    ctx != l->ctx || graph_context_id(ctx) != l->ctx_id) continue;
            }
            CUstreamCaptureStatus status;
            cuuint64_t origin_id;
            CUgraph origin_graph;
            if (graph_capture_info(l->stream, &status, &origin_id, &origin_graph) != CUDA_SUCCESS ||
                status != CU_STREAM_CAPTURE_STATUS_ACTIVE || origin_id != id || origin_graph != graph) continue;
        }
        l->id = id;
        l->graph = graph;
        break;
    }
    graph_unlock();
    return CUDA_SUCCESS;
}

/** Admit captured allocations before the driver records their nodes. */
static CUresult allocate_captured(CUdeviceptr *address, size_t size, CUdevice dev,
                                  CUmemoryPool pool, CUstream stream, int from_pool, int *capturing) {
    CUstreamCaptureStatus cap;
    cuuint64_t id;
    CUgraph graph;
    CUresult res = graph_capture_info(stream, &cap, &id, &graph);
    *capturing = res != CUDA_SUCCESS || cap != CU_STREAM_CAPTURE_STATUS_NONE;
    if (res != CUDA_SUCCESS || !*capturing) return res;
    if (graph == NULL) return CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
    res = graph_capture_observe(stream, id, graph);
    if (res != CUDA_SUCCESS) return res;
    graph_charge_entry *entry;
    res = graph_alloc_begin(graph, dev, size, id, 1, &entry);
    if (res != CUDA_SUCCESS) return res;
    res = from_pool
        ? CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemAllocFromPoolAsync, address, size, pool, stream)
        : CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemAllocAsync, address, size, stream);
    graph_alloc_end(entry, res == CUDA_SUCCESS ? *address : 0, res);
    return res;
}

/** The device of an explicit stream, read through the stream's context. */
static CUresult stream_context_device(CUstream stream, CUdevice *dev) {
    CUcontext owner, current;
    CUresult res;
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuStreamGetCtx_v2) != NULL) {
        /* For a green stream, v2 returns its device's primary context in owner. */
        CUgreenCtx green;
        res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuStreamGetCtx_v2, stream, &owner, &green);
    } else if (CUDA_FIND_ENTRY(cuda_library_entry, cuStreamGetCtx) != NULL) {
        res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuStreamGetCtx, stream, &owner);
    } else {
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    if (res != CUDA_SUCCESS) return res;
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetCurrent, &current);
    if (res != CUDA_SUCCESS) return res;
    if (current == owner) return cuCtxGetDevice(dev);

    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxPushCurrent_v2, owner);
    if (res != CUDA_SUCCESS) return res;
    res = cuCtxGetDevice(dev);
    CUcontext popped;
    CUresult pop = CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxPopCurrent_v2, &popped);
    return res == CUDA_SUCCESS ? pop : res;
}

/** Default streams use the current context. An explicit stream has its own owner. */
CUresult resolve_stream_device(CUstream stream, CUdevice *dev) {
    if (stream == NULL || stream == CU_STREAM_LEGACY || stream == CU_STREAM_PER_THREAD)
        return cuCtxGetDevice(dev);
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuStreamGetDevice) != NULL)
        return CUDA_OVERRIDE_CALL(cuda_library_entry, cuStreamGetDevice, stream, dev);
    /* Older drivers expose the stream's context but no direct device query. */
    return stream_context_device(stream, dev);
}

/* The device of a stream that may be capturing. cuStreamGetDevice on a
 * capturing stream fails with CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED and
 * invalidates the capture, in every capture mode; reading the stream's
 * context is allowed during capture. */
static CUresult resolve_capture_stream_device(CUstream stream, CUdevice *dev) {
    if (stream == NULL || stream == CU_STREAM_LEGACY || stream == CU_STREAM_PER_THREAD)
        return cuCtxGetDevice(dev);
    CUstreamCaptureStatus cap = CU_STREAM_CAPTURE_STATUS_NONE;
    cuuint64_t id;
    CUgraph graph;
    if (graph_capture_info(stream, &cap, &id, &graph) == CUDA_SUCCESS &&
        cap != CU_STREAM_CAPTURE_STATUS_NONE) {
        return stream_context_device(stream, dev);
    }
    return resolve_stream_device(stream, dev);
}

/** Reserve captured allocation quota before native stream-selected allocation. */
int add_chunk_async(CUdeviceptr *address, size_t size, CUstream hStream) {
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemAllocAsync) == NULL) {
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    if (address == NULL) {
        return CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemAllocAsync, address, size, hStream);
    }
    size_t addr = 0;
    CUdevice dev;
    CUresult res = resolve_capture_stream_device(hStream, &dev);
    if (res != CUDA_SUCCESS) return res;
    int capturing;
    res = allocate_captured(address, size, dev, NULL, hStream, 0, &capturing);
    if (capturing) return res;
    /* Resolve the stream device's current pool once up front and allocate
     * directly from that pool handle so driver allocation and high-water
     * accounting always target the same pool under concurrent switches. */
    CUmemoryPool pool = NULL;
    res = CUDA_FIND_ENTRY(cuda_library_entry, cuDeviceGetMemPool) == NULL
        ? CUDA_ERROR_NOT_SUPPORTED
        : CUDA_OVERRIDE_CALL(cuda_library_entry, cuDeviceGetMemPool, &pool, dev);
    size_t reserved;
    if (reserve_async_memory(dev, res == CUDA_SUCCESS ? pool : NULL, size,
                             &reserved) != CUDA_SUCCESS)
        return CUDA_ERROR_OUT_OF_MEMORY;
    if (res != CUDA_SUCCESS) {
        LOG_ERROR("cuDeviceGetMemPool failed res=%d", res);
        release_device_memory(dev, reserved);
        return res;
    }

    allocated_list_entry *e;
    if (new_allocated_list_entry(&e, addr, size, dev) != 0) {
        release_device_memory(dev, reserved);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    async_pool_limit_entry *spare = malloc(sizeof(*spare));
    if (spare == NULL) {
        release_device_memory(dev, reserved);
        free_untracked_async_entry(e, hStream, 0);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    /* Callers hold mutex (serializing cuDeviceSetMemPool and cuMemPoolDestroy);
     * the cuMemAllocAsync fallback is only for partial unit-test stub tables. */
    res = CUDA_FIND_ENTRY(cuda_library_entry, cuMemAllocFromPoolAsync) != NULL
        ? CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemAllocFromPoolAsync,
                             &e->entry->address, size, pool, hStream)
        : CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemAllocAsync,
                             &e->entry->address, size, hStream);
    if (res != CUDA_SUCCESS) {
        LOG_ERROR("cuMemAllocAsync failed res=%d", res);
        free(spare);
        free_untracked_async_entry(e, hStream, 0);
        release_device_memory(dev, reserved);
        return res;
    }
    CUdeviceptr allocated = e->entry->address;
    res = account_async_chunk(e, size, reserved, pool, hStream, spare);
    if (res == CUDA_SUCCESS) {
        *address = allocated;
    }
    return res;
}

#if CUDA_VERSION >= 13000
#define HAMI_MEM_ALLOCATION_TYPE_MANAGED CU_MEM_ALLOCATION_TYPE_MANAGED
#else
#define HAMI_MEM_ALLOCATION_TYPE_MANAGED 0x2
#endif

static int match_typed_mem_pool(CUmemoryPool pool,
                                CUmemLocationType loc_type, int loc_id) {
    int has_default = CUDA_FIND_ENTRY(cuda_library_entry, cuMemGetDefaultMemPool) != NULL;
    int has_current = CUDA_FIND_ENTRY(cuda_library_entry, cuMemGetMemPool) != NULL;
    if (!has_default && !has_current) {
        return 0;
    }
    static const unsigned int kTypes[2] = {
        CU_MEM_ALLOCATION_TYPE_PINNED,
        HAMI_MEM_ALLOCATION_TYPE_MANAGED,
    };
    CUmemLocation loc;
    loc.type = loc_type;
    loc.id = loc_id;
    for (size_t i = 0; i < 2; i++) {
        CUmemoryPool candidate = NULL;
        if (has_default &&
            CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemGetDefaultMemPool,
                               &candidate, &loc, kTypes[i]) == CUDA_SUCCESS &&
            candidate == pool) {
            return 1;
        }
        candidate = NULL;
        if (has_current &&
            CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemGetMemPool,
                               &candidate, &loc, kTypes[i]) == CUDA_SUCCESS &&
            candidate == pool) {
            return 1;
        }
    }
    return 0;
}

/** Resolve whether a caller-supplied pool is device-backed and which GPU owns it. */
static CUresult async_pool_device(CUmemoryPool pool, CUstream stream,
                                  int *is_device, CUdevice *dev) {
    if (mem_pool_lookup_device(pool, is_device, dev)) {
        return CUDA_SUCCESS;
    }
    if (pool != NULL) {
        if (CUDA_FIND_ENTRY(cuda_library_entry, cuDeviceGetCount) != NULL &&
            (CUDA_FIND_ENTRY(cuda_library_entry, cuDeviceGetDefaultMemPool) != NULL ||
             CUDA_FIND_ENTRY(cuda_library_entry, cuDeviceGetMemPool) != NULL ||
             CUDA_FIND_ENTRY(cuda_library_entry, cuMemGetDefaultMemPool) != NULL ||
             CUDA_FIND_ENTRY(cuda_library_entry, cuMemGetMemPool) != NULL)) {
            int count = 0;
            if (CUDA_OVERRIDE_CALL(cuda_library_entry, cuDeviceGetCount, &count) == CUDA_SUCCESS) {
                if (count > CUDA_DEVICE_MAX_COUNT) {
                    count = CUDA_DEVICE_MAX_COUNT;
                }
                for (int d = 0; d < count; d++) {
                    CUmemoryPool candidate = NULL;
                    if (CUDA_FIND_ENTRY(cuda_library_entry, cuDeviceGetDefaultMemPool) != NULL &&
                        CUDA_OVERRIDE_CALL(cuda_library_entry, cuDeviceGetDefaultMemPool,
                                           &candidate, d) == CUDA_SUCCESS &&
                        candidate == pool) {
                        *is_device = 1;
                        *dev = d;
                        return CUDA_SUCCESS;
                    }
                    candidate = NULL;
                    if (CUDA_FIND_ENTRY(cuda_library_entry, cuDeviceGetMemPool) != NULL &&
                        CUDA_OVERRIDE_CALL(cuda_library_entry, cuDeviceGetMemPool,
                                           &candidate, d) == CUDA_SUCCESS &&
                        candidate == pool) {
                        *is_device = 1;
                        *dev = d;
                        return CUDA_SUCCESS;
                    }
                    if (match_typed_mem_pool(pool, CU_MEM_LOCATION_TYPE_DEVICE, d)) {
                        *is_device = 1;
                        *dev = d;
                        return CUDA_SUCCESS;
                    }
                }
            }
        }
#if CUDA_VERSION >= 12020
        if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemGetDefaultMemPool) != NULL ||
            CUDA_FIND_ENTRY(cuda_library_entry, cuMemGetMemPool) != NULL) {
            if (match_typed_mem_pool(pool, CU_MEM_LOCATION_TYPE_HOST, 0) ||
                match_typed_mem_pool(pool, CU_MEM_LOCATION_TYPE_HOST_NUMA_CURRENT, 0)) {
                *is_device = 0;
                return CUDA_SUCCESS;
            }
            for (int node = 0; node < 16; node++) {
                if (match_typed_mem_pool(pool, CU_MEM_LOCATION_TYPE_HOST_NUMA, node)) {
                    *is_device = 0;
                    return CUDA_SUCCESS;
                }
            }
        }
#endif
    }
    /* An explicit pool can belong to neither the current nor the stream device.
     * Query its location only outside capture, where pool attributes are legal. */
#if CUDA_VERSION >= 13020
    if (pool != NULL && CUDA_FIND_ENTRY(cuda_library_entry, cuMemPoolGetAttribute) != NULL) {
        CUstreamCaptureStatus cap;
        cuuint64_t id;
        CUgraph graph;
        CUresult res = graph_capture_info(stream, &cap, &id, &graph);
        if (res != CUDA_SUCCESS) return res;
        if (cap != CU_STREAM_CAPTURE_STATUS_NONE) return CUDA_ERROR_NOT_SUPPORTED;

        CUmemLocationType type;
        res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemPoolGetAttribute, pool,
                                 CU_MEMPOOL_ATTR_LOCATION_TYPE, &type);
        if (res != CUDA_SUCCESS) return res;
        if (type == CU_MEM_LOCATION_TYPE_HOST || type == CU_MEM_LOCATION_TYPE_HOST_NUMA ||
            type == CU_MEM_LOCATION_TYPE_HOST_NUMA_CURRENT) {
            *is_device = 0;
            return CUDA_SUCCESS;
        }
        if (type != CU_MEM_LOCATION_TYPE_DEVICE) return CUDA_ERROR_NOT_SUPPORTED;
        res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemPoolGetAttribute, pool,
                                 CU_MEMPOOL_ATTR_LOCATION_ID, dev);
        if (res != CUDA_SUCCESS) return res;
        if (*dev < 0 || *dev >= CUDA_DEVICE_MAX_COUNT) return CUDA_ERROR_INVALID_DEVICE;
        *is_device = 1;
        return CUDA_SUCCESS;
    }
#endif
    return pool == NULL ? CUDA_ERROR_INVALID_VALUE : CUDA_ERROR_NOT_SUPPORTED;
}

/** Reserve captured allocation quota before native caller-pool allocation. */
int add_chunk_from_pool_async(CUdeviceptr *address, size_t size, CUmemoryPool pool, CUstream hStream) {
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemAllocFromPoolAsync) == NULL) {
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    if (address == NULL) {
        return CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemAllocFromPoolAsync,
                                  address, size, pool, hStream);
    }
    size_t addr = 0;
    int is_device = 1;
    CUdevice dev = 0;
    CUresult res = async_pool_device(pool, hStream, &is_device, &dev);
    if (res != CUDA_SUCCESS) return res;
    if (!is_device) {
        return CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemAllocFromPoolAsync,
                                  address, size, pool, hStream);
    }
    int capturing;
    res = allocate_captured(address, size, dev, pool, hStream, 1, &capturing);
    if (capturing) return res;
    size_t reserved;
    if (reserve_async_memory(dev, pool, size, &reserved) != CUDA_SUCCESS)
        return CUDA_ERROR_OUT_OF_MEMORY;

    allocated_list_entry *e;
    if (new_allocated_list_entry(&e, addr, size, dev) != 0) {
        release_device_memory(dev, reserved);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    async_pool_limit_entry *spare = malloc(sizeof(*spare));
    if (spare == NULL) {
        release_device_memory(dev, reserved);
        free_untracked_async_entry(e, hStream, 0);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemAllocFromPoolAsync,
                             &e->entry->address, size, pool, hStream);
    if (res != CUDA_SUCCESS) {
        LOG_ERROR("cuMemAllocFromPoolAsync failed res=%d", res);
        free(spare);
        free_untracked_async_entry(e, hStream, 0);
        release_device_memory(dev, reserved);
        return res;
    }
    CUdeviceptr allocated = e->entry->address;
    /* Account against the caller's pool, not the default. */
    res = account_async_chunk(e, size, reserved, pool, hStream, spare);
    if (res == CUDA_SUCCESS) {
        *address = allocated;
    }
    return res;
}

int allocate_async_raw(CUdeviceptr *dptr, size_t size, CUstream hStream) {
    int tmp;
    module_graph_enter();
    memory_op_enter();
    pthread_mutex_lock(&mutex);
    tmp = add_chunk_async(dptr,size,hStream);
    pthread_mutex_unlock(&mutex);
    memory_op_leave();
    module_graph_leave();
    return tmp;
}

int allocate_from_pool_async_raw(CUdeviceptr *dptr, size_t size, CUmemoryPool pool, CUstream hStream) {
    int tmp;
    module_graph_enter();
    memory_op_enter();
    pthread_mutex_lock(&mutex);
    tmp = add_chunk_from_pool_async(dptr, size, pool, hStream);
    pthread_mutex_unlock(&mutex);
    memory_op_leave();
    module_graph_leave();
    return tmp;
}

CUresult set_device_mem_pool_raw(CUdevice dev, CUmemoryPool pool) {
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuDeviceSetMemPool) == NULL) {
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    CUresult res;
    no_cancel_enter();
    pthread_mutex_lock(&mutex);
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuDeviceSetMemPool, dev, pool);
    pthread_mutex_unlock(&mutex);
    no_cancel_leave();
    return res;
}

CUresult destroy_mem_pool_raw(CUmemoryPool pool) {
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuMemPoolDestroy) == NULL) {
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    CUresult res;
    /* Memory still in use stays on the device in no pool. */
    module_graph_enter_whole_load();
    no_cancel_enter();
    pthread_mutex_lock(&mutex);
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemPoolDestroy, pool);
    if (res == CUDA_SUCCESS) {
        mem_pool_forget(pool);
        async_pool_limit_forget(pool);
    }
    pthread_mutex_unlock(&mutex);
    no_cancel_leave();
    module_graph_leave();
    return res;
}

/* A NULL handle marks a context limit's reservation (see
 * module_adjust_limit_reserve); it is charged as context memory. */
typedef struct module_alloc_entry {
    CUmodule handle;
    CUcontext ctx;
    cuuint64_t ctx_id;
    CUdevice dev;
    size_t size;
    /* On a limit's reservation: the part of size charged for raising the
     * malloc heap, which the driver has not backed yet. */
    size_t heap;
    /* Set when the heap limit could not be read after a change: the limit
     * the charge was made for, which the next change is measured from. */
    size_t heap_charged_limit;
    int heap_limit_unread;
    /* On a limit's reservation: the part of size charged for the malloc
     * heap, backed or not. Only a heap change refunds it. */
    size_t heap_held;
    /* The part of size charged for executable graphs. */
    size_t graph_held;
    struct module_alloc_entry *next;
} module_alloc_entry_t;

static void release_entry_memory(const module_alloc_entry_t *entry) {
    release_typed_memory(entry->dev, entry->size, entry->handle == NULL ? 0 : 1);
}

/* module_load_lock is a ticket lock: callers get it in the order they
 * asked. With eager loading, context creation and teardown take it too, and a
 * plain mutex let threads creating and destroying contexts in a loop take it
 * again and again ahead of a waiting library load. */
static pthread_mutex_t module_load_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t module_load_turn = PTHREAD_COND_INITIALIZER;
static uint64_t module_load_next_ticket;
static uint64_t module_load_serving;
static pthread_mutex_t module_list_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t module_atfork_once = PTHREAD_ONCE_INIT;
static module_alloc_entry_t *module_alloc_list;

/* Kernels taken from a CUlibrary (cuLibraryGetKernel), and the contexts each
 * one has been used in.  With lazy loading the driver places a library's code
 * and globals in a context on the first use of one of its kernels there, so
 * that first use is sampled and charged to the library. */
typedef struct module_kernel_use {
    CUcontext ctx;
    /* The use ran but its post-launch sample failed; module_pending holds
     * its baseline until a later sample charges it. */
    int pending;
    struct module_kernel_use *next;
} module_kernel_use_t;

typedef struct module_kernel_entry {
    const void *kernel;
    const void *library;
    module_kernel_use_t *used;
    struct module_kernel_entry *next;
} module_kernel_entry_t;

#define MODULE_KERNEL_BUCKETS 1024
static module_kernel_entry_t *module_kernels[MODULE_KERNEL_BUCKETS];
static _Atomic size_t module_kernel_count;
/* Bumped whenever a kernel use could stop being true or a kernel appears, so
 * per-thread caches of uses seen (event.c) never answer from stale state. */
static _Atomic uint64_t module_kernel_gen = 1;

static size_t module_kernel_bucket(const void *kernel) {
    return ((uintptr_t)kernel >> 4) % MODULE_KERNEL_BUCKETS;
}

static void free_kernel_entry(module_kernel_entry_t *entry) {
    while (entry->used != NULL) {
        module_kernel_use_t *next = entry->used->next;
        free(entry->used);
        entry->used = next;
    }
    free(entry);
}

static void clear_module_kernels_locked(void) {
    for (size_t i = 0; i < MODULE_KERNEL_BUCKETS; i++) {
        while (module_kernels[i] != NULL) {
            module_kernel_entry_t *next = module_kernels[i]->next;
            free_kernel_entry(module_kernels[i]);
            module_kernels[i] = next;
        }
    }
    atomic_store(&module_kernel_count, 0);
    atomic_fetch_add(&module_kernel_gen, 1);
}

/* Context teardowns in progress, and a count bumped as each starts and ends,
 * so a limit measurement can tell that freed context memory may be in it. */
static int ctx_teardown_active;
static uint64_t ctx_teardown_gen;
static CUcontext module_primary_ctx[CUDA_DEVICE_MAX_COUNT];
static cuuint64_t module_primary_ctx_id[CUDA_DEVICE_MAX_COUNT];
static pid_t module_owner_pid;

/* Contexts made with cuCtxCreate.  An eager library load is placed in each
 * of them as well as in the primary context. */
typedef struct module_ctx {
    CUcontext ctx;
    cuuint64_t id;
    CUdevice dev;
    struct module_ctx *next;
} module_ctx_t;
static module_ctx_t *module_created_ctxs;

/* Eager libraries still loaded, with the part one context holds on dev.  The
 * driver places them in every context created later as well. */
typedef struct module_eager_lib {
    CUmodule handle;
    CUdevice dev;
    size_t part;
    struct module_eager_lib *next;
} module_eager_lib_t;
static module_eager_lib_t *module_eager_libs;

/* A placement whose sample after the native call failed.  Its baseline is
 * process-wide, so a device holds at most one: every later sample on the
 * device charges it first (module_pending_resolve), before anything else can
 * be placed there and make the difference ambiguous. */
typedef struct {
    int active;
    CUmodule handle;        /* NULL: an executable graph */
    const void *kernel;     /* a kernel's first use, marked used once charged */
    CUcontext ctx;          /* NULL: an eager load whose context went away */
    cuuint64_t ctx_id;
    int every_context;      /* an eager load, split among the device's contexts */
    int64_t before;
    module_alloc_entry_t *record;
} module_pending_t;
static module_pending_t module_pending[CUDA_DEVICE_MAX_COUNT];

static void clear_local_module_entries_locked(void) {
    while (module_alloc_list != NULL) {
        module_alloc_entry_t *next = module_alloc_list->next;
        free(module_alloc_list);
        module_alloc_list = next;
    }
    clear_module_kernels_locked();
    while (module_created_ctxs != NULL) {
        module_ctx_t *next = module_created_ctxs->next;
        free(module_created_ctxs);
        module_created_ctxs = next;
    }
    while (module_eager_libs != NULL) {
        module_eager_lib_t *next = module_eager_libs->next;
        free(module_eager_libs);
        module_eager_libs = next;
    }
    for (int d = 0; d < CUDA_DEVICE_MAX_COUNT; d++) {
        free(module_pending[d].record);
    }
    memset(module_pending, 0, sizeof(module_pending));
    memset(module_primary_ctx, 0, sizeof(module_primary_ctx));
    memset(module_primary_ctx_id, 0, sizeof(module_primary_ctx_id));
    __atomic_store_n(&ctx_teardown_active, 0, __ATOMIC_SEQ_CST);
}

static void reset_module_tracking_after_fork(void) {
    module_load_mutex = (pthread_mutex_t)PTHREAD_MUTEX_INITIALIZER;
    module_load_turn = (pthread_cond_t)PTHREAD_COND_INITIALIZER;
    module_load_next_ticket = 0;
    module_load_serving = 0;
    module_list_mutex = (pthread_mutex_t)PTHREAD_MUTEX_INITIALIZER;
    clear_local_module_entries_locked();
    module_owner_pid = getpid();
}

static void register_module_atfork(void) {
    pthread_atfork(NULL, NULL, reset_module_tracking_after_fork);
}

static void reset_module_list_if_forked_locked(void) {
    pid_t self = getpid();
    if (module_owner_pid != 0 && module_owner_pid != self) {
        clear_local_module_entries_locked();
    }
    module_owner_pid = self;
}

static void lock_module_list(void) {
    pthread_once(&module_atfork_once, register_module_atfork);
    pthread_mutex_lock(&module_list_mutex);
    reset_module_list_if_forked_locked();
}

void module_load_lock(void) {
    int cancel_state;
    pthread_once(&module_atfork_once, register_module_atfork);
    /* Waiting for a turn is no cancellation point, as with a mutex: a waiter
     * cancelled here would leave its ticket unserved and stop every later one. */
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &cancel_state);
    pthread_mutex_lock(&module_load_mutex);
    uint64_t ticket = module_load_next_ticket++;
    while (ticket != module_load_serving) {
        pthread_cond_wait(&module_load_turn, &module_load_mutex);
    }
    pthread_mutex_unlock(&module_load_mutex);
    pthread_setcancelstate(cancel_state, NULL);
}

void module_load_unlock(void) {
    pthread_mutex_lock(&module_load_mutex);
    module_load_serving++;
    pthread_cond_broadcast(&module_load_turn);
    pthread_mutex_unlock(&module_load_mutex);
}

/* Already placed by the driver and cannot be taken back: charge it even past
 * the limit so that later allocations are refused. */
static void charge_resident(CUdevice dev, size_t size) {
    lock_shrreg();
    add_gpu_device_memory_usage(getpid(), dev, size, 1);
    unlock_shrreg();
}

void *module_record_reserve(void) {
    return malloc(sizeof(module_alloc_entry_t));
}

void module_record_discard(void *record) {
    free(record);
}

/* entry, if not NULL, was reserved before the driver placed anything and is
 * consumed here. */
static CUresult module_record(CUmodule handle, CUcontext ctx, cuuint64_t ctx_id,
                              CUdevice dev, size_t size, int resident,
                              module_alloc_entry_t *entry) {
    if (handle == NULL || size == 0) {
        free(entry);
        return CUDA_SUCCESS;
    }
    no_cancel_enter();
    if (entry == NULL) {
        entry = malloc(sizeof(*entry));
    }
    if (entry == NULL) {
        /* Resident callers reserve their entry before the native call, so
         * only an admission can get here; it is refused and rolled back. */
        no_cancel_leave();
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    CUresult ret = CUDA_SUCCESS;
    if (resident) {
        charge_resident(dev, size);
    } else {
        ret = reserve_module_memory(dev, size);
    }
    if (ret != CUDA_SUCCESS) {
        free(entry);
        no_cancel_leave();
        return ret;
    }
    entry->handle = handle;
    entry->ctx = ctx;
    entry->ctx_id = ctx_id;
    memory_owner_context(&entry->ctx, &entry->ctx_id);
    entry->dev = dev;
    entry->size = size;

    lock_module_list();
    entry->next = module_alloc_list;
    module_alloc_list = entry;
    pthread_mutex_unlock(&module_list_mutex);
    no_cancel_leave();
    return CUDA_SUCCESS;
}

CUresult module_admit_loaded(CUmodule handle, CUcontext ctx, cuuint64_t ctx_id,
                             CUdevice dev, size_t size) {
    return module_record(handle, ctx, ctx_id, dev, size, 0, NULL);
}

void module_charge_resident(CUmodule handle, CUcontext ctx, cuuint64_t ctx_id,
                            CUdevice dev, size_t size, void *record) {
    if (record == NULL && handle != NULL && size != 0) {
        LOG_WARN("no reserved record for %zu resident bytes on dev=%d, not charged",
                 size, dev);
        return;
    }
    (void)module_record(handle, ctx, ctx_id, dev, size, 1, record);
}

/* The driver places an eager library load in every live context of the
 * device, and the sample sees their sum.  Each context is charged an equal
 * part, since each holds the same code and globals, so destroying one gives
 * back only its part and unloading the library gives back all of them.  The
 * context the load ran in takes the remainder.  If any part cannot be
 * recorded the load is refused, so it is rolled back rather than refunded
 * to the wrong context later. */
static CUresult split_library_charge(CUmodule handle, CUcontext ctx, cuuint64_t ctx_id,
                                    CUdevice dev, size_t size, int resident) {
    if (handle == NULL || size == 0) {
        return CUDA_SUCCESS;
    }
    unsigned int flags = 0;
    int primary_active = 0;
    if (dev >= 0 && dev < CUDA_DEVICE_MAX_COUNT &&
        CUDA_FIND_ENTRY(cuda_library_entry, cuDevicePrimaryCtxGetState) != NULL &&
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuDevicePrimaryCtxGetState, dev, &flags,
                           &primary_active) != CUDA_SUCCESS) {
        primary_active = 0;
    }
    no_cancel_enter();
    module_alloc_entry_t *own = malloc(sizeof(*own));
    module_eager_lib_t *eager = malloc(sizeof(*eager));
    if (own == NULL || eager == NULL) {
        free(own);
        free(eager);
        no_cancel_leave();
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    CUresult ret = CUDA_SUCCESS;
    if (resident) {
        charge_resident(dev, size);
    } else {
        ret = reserve_module_memory(dev, size);
    }
    if (ret != CUDA_SUCCESS) {
        free(own);
        free(eager);
        no_cancel_leave();
        return ret;
    }
    own->handle = handle;
    /* A green context's memory belongs to its primary context: resolve it
     * first, so the walk below does not count the primary context twice. */
    memory_owner_context(&ctx, &ctx_id);
    own->ctx = ctx;
    own->ctx_id = ctx_id;
    own->dev = dev;
    own->size = size;

    /* Listing the contexts and linking their parts under one lock means a
     * context destroyed meanwhile either is not charged or is refunded.  Every
     * context gets a record, however many there are. */
    lock_module_list();
    module_alloc_entry_t *parts = NULL;
    size_t n = 0;
    int failed = 0;
    for (module_ctx_t *c = module_created_ctxs; c != NULL && !failed; c = c->next) {
        if (c->dev != dev || (c->ctx == ctx && c->id == ctx_id)) {
            continue;
        }
        module_alloc_entry_t *entry = malloc(sizeof(*entry));
        if (entry == NULL) {
            failed = 1;
            break;
        }
        entry->ctx = c->ctx;
        entry->ctx_id = c->id;
        entry->next = parts;
        parts = entry;
        n++;
    }
    if (!failed && primary_active && module_primary_ctx[dev] != NULL &&
        !(module_primary_ctx[dev] == ctx && module_primary_ctx_id[dev] == ctx_id)) {
        module_alloc_entry_t *entry = malloc(sizeof(*entry));
        if (entry == NULL) {
            failed = 1;
        } else {
            entry->ctx = module_primary_ctx[dev];
            entry->ctx_id = module_primary_ctx_id[dev];
            entry->next = parts;
            parts = entry;
            n++;
        }
    }
    if (failed) {
        pthread_mutex_unlock(&module_list_mutex);
        while (parts != NULL) {
            module_alloc_entry_t *next = parts->next;
            free(parts);
            parts = next;
        }
        free(own);
        free(eager);
        release_module_memory(dev, size);
        no_cancel_leave();
        LOG_WARN("cannot record the per-context parts of a library load on dev=%d", dev);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    size_t part = size / (n + 1);
    while (parts != NULL) {
        module_alloc_entry_t *entry = parts;
        parts = entry->next;
        entry->handle = handle;
        entry->dev = dev;
        entry->size = part;
        own->size -= part;
        entry->next = module_alloc_list;
        module_alloc_list = entry;
    }
    own->next = module_alloc_list;
    module_alloc_list = own;
    eager->handle = handle;
    eager->dev = dev;
    eager->part = part;
    eager->next = module_eager_libs;
    module_eager_libs = eager;
    pthread_mutex_unlock(&module_list_mutex);
    no_cancel_leave();
    return CUDA_SUCCESS;
}

static module_alloc_entry_t *find_limit_entry_locked(CUcontext ctx, cuuint64_t ctx_id,
                                                     CUdevice dev) {
    module_alloc_entry_t *entry = module_alloc_list;
    while (entry != NULL && !(entry->handle == NULL && entry->ctx == ctx &&
                              entry->ctx_id == ctx_id && entry->dev == dev)) {
        entry = entry->next;
    }
    return entry;
}

size_t module_heap_unbacked(CUcontext ctx, cuuint64_t ctx_id, CUdevice dev) {
    size_t heap = 0;
    memory_owner_context(&ctx, &ctx_id);
    no_cancel_enter();
    lock_module_list();
    module_alloc_entry_t *entry = find_limit_entry_locked(ctx, ctx_id, dev);
    if (entry != NULL) {
        heap = entry->heap;
    }
    pthread_mutex_unlock(&module_list_mutex);
    no_cancel_leave();
    return heap;
}

void module_heap_unbacked_set(CUcontext ctx, cuuint64_t ctx_id, CUdevice dev, size_t heap) {
    memory_owner_context(&ctx, &ctx_id);
    no_cancel_enter();
    lock_module_list();
    module_alloc_entry_t *entry = find_limit_entry_locked(ctx, ctx_id, dev);
    if (entry != NULL) {
        entry->heap = heap;
    }
    pthread_mutex_unlock(&module_list_mutex);
    no_cancel_leave();
}

int module_heap_charged_limit(CUcontext ctx, cuuint64_t ctx_id, CUdevice dev,
                              size_t *limit) {
    int unread = 0;
    memory_owner_context(&ctx, &ctx_id);
    no_cancel_enter();
    lock_module_list();
    module_alloc_entry_t *entry = find_limit_entry_locked(ctx, ctx_id, dev);
    if (entry != NULL && entry->heap_limit_unread) {
        unread = 1;
        *limit = entry->heap_charged_limit;
    }
    pthread_mutex_unlock(&module_list_mutex);
    no_cancel_leave();
    return unread;
}

void module_heap_charged_limit_set(CUcontext ctx, cuuint64_t ctx_id, CUdevice dev,
                                   int unread, size_t limit) {
    memory_owner_context(&ctx, &ctx_id);
    no_cancel_enter();
    lock_module_list();
    module_alloc_entry_t *entry = find_limit_entry_locked(ctx, ctx_id, dev);
    if (entry != NULL) {
        entry->heap_limit_unread = unread;
        entry->heap_charged_limit = unread ? limit : 0;
    }
    pthread_mutex_unlock(&module_list_mutex);
    no_cancel_leave();
}

/* heap is 1 for a heap change, 2 for executable graphs and 0 for another
 * limit: each refunds only what it was charged, so a stack refund that was
 * never charged cannot take what the heap still holds. */
static CUresult adjust_limit_reserve(CUcontext ctx, cuuint64_t ctx_id, CUdevice dev,
                                     int64_t delta, int force, int heap) {
    if (ctx == NULL || delta == 0) {
        return CUDA_SUCCESS;
    }
    memory_owner_context(&ctx, &ctx_id);
    no_cancel_enter();
    if (delta > 0) {
        /* cuCtxSetLimit creates the context's entry before the driver call
         * (module_prepare_limit_entry), so a charge always has an entry to
         * land on and nothing is allocated here. */
        lock_module_list();
        int tracked = find_limit_entry_locked(ctx, ctx_id, dev) != NULL;
        pthread_mutex_unlock(&module_list_mutex);
        if (!tracked && !force) {
            no_cancel_leave();
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        if (force) {
            /* Memory the driver keeps whatever happens here. */
            lock_shrreg();
            add_gpu_device_memory_usage(getpid(), dev, (size_t)delta, 0);
            unlock_shrreg();
        } else {
            CUresult ret = reserve_typed_memory(dev, (size_t)delta, 0);
            if (ret != CUDA_SUCCESS) {
                no_cancel_leave();
                return ret;
            }
        }
        lock_module_list();
        module_alloc_entry_t *entry = find_limit_entry_locked(ctx, ctx_id, dev);
        if (entry != NULL) {
            entry->size += (size_t)delta;
            if (heap == 1) {
                entry->heap_held += (size_t)delta;
            } else if (heap == 2) {
                entry->graph_held += (size_t)delta;
            }
        } else {
            /* Only if the context is destroyed while its limit is being set:
             * the charge stays until the process exits, never undercounted. */
            LOG_WARN("no limit entry for a charge of %" PRId64 " on dev=%d",
                     delta, dev);
        }
        pthread_mutex_unlock(&module_list_mutex);
        no_cancel_leave();
        return CUDA_SUCCESS;
    }

    size_t refund = 0;
    module_alloc_entry_t *emptied = NULL;
    lock_module_list();
    module_alloc_entry_t **pp = &module_alloc_list;
    while (*pp != NULL && !((*pp)->handle == NULL && (*pp)->ctx == ctx &&
                            (*pp)->ctx_id == ctx_id && (*pp)->dev == dev)) {
        pp = &(*pp)->next;
    }
    if (*pp != NULL) {
        /* Refund at most what this context was charged for this limit. */
        size_t held = heap == 1 ? (*pp)->heap_held : heap == 2 ? (*pp)->graph_held
                                                               : (*pp)->size - (*pp)->heap_held - (*pp)->graph_held;
        refund = (size_t)(-delta) < held ? (size_t)(-delta) : held;
        (*pp)->size -= refund;
        if (heap == 1) {
            (*pp)->heap_held -= refund;
        } else if (heap == 2) {
            (*pp)->graph_held -= refund;
        }
        if ((*pp)->size == 0) {
            emptied = *pp;
            *pp = emptied->next;
        }
    }
    pthread_mutex_unlock(&module_list_mutex);

    free(emptied);
    if (refund > 0) {
        release_typed_memory(dev, refund, 0);
    }
    no_cancel_leave();
    return CUDA_SUCCESS;
}

CUresult module_adjust_limit_reserve(CUcontext ctx, cuuint64_t ctx_id,
                                     CUdevice dev, int64_t delta, int force) {
    return adjust_limit_reserve(ctx, ctx_id, dev, delta, force, 0);
}

CUresult module_adjust_graph_reserve(CUcontext ctx, cuuint64_t ctx_id,
                                     CUdevice dev, int64_t delta) {
    return adjust_limit_reserve(ctx, ctx_id, dev, delta, 1, 2);
}

CUresult module_adjust_heap_reserve(CUcontext ctx, cuuint64_t ctx_id,
                                    CUdevice dev, int64_t delta, int force) {
    return adjust_limit_reserve(ctx, ctx_id, dev, delta, force, 1);
}

CUresult module_admit_library_load(CUmodule handle, CUcontext ctx, cuuint64_t ctx_id,
                                   CUdevice dev, size_t size) {
    return split_library_charge(handle, ctx, ctx_id, dev, size, 0);
}

/* The same split for an eager placement that is already resident and cannot
 * be undone, charged even past the limit. */
CUresult module_charge_library_resident(CUmodule handle, CUcontext ctx, cuuint64_t ctx_id,
                                        CUdevice dev, size_t size) {
    return split_library_charge(handle, ctx, ctx_id, dev, size, 1);
}

/* One live context per device other than skip, for an eager load to sample
 * every device it is placed on. */
size_t module_live_contexts(CUdevice skip, module_live_ctx_t *out, size_t max) {
    size_t n = 0;
    module_live_ctx_t primaries[CUDA_DEVICE_MAX_COUNT];
    size_t np = 0;
    lock_module_list();
    for (module_ctx_t *c = module_created_ctxs; c != NULL; c = c->next) {
        int seen = c->dev == skip;
        for (size_t i = 0; i < n && !seen; i++) {
            seen = out[i].dev == c->dev;
        }
        if (!seen && n < max) {
            out[n++] = (module_live_ctx_t){c->dev, c->ctx, c->id};
        }
    }
    for (CUdevice d = 0; d < CUDA_DEVICE_MAX_COUNT; d++) {
        if (module_primary_ctx[d] != NULL && d != skip) {
            primaries[np++] = (module_live_ctx_t){d, module_primary_ctx[d],
                                                  module_primary_ctx_id[d]};
        }
    }
    pthread_mutex_unlock(&module_list_mutex);
    for (size_t p = 0; p < np && n < max; p++) {
        int seen = 0;
        for (size_t i = 0; i < n && !seen; i++) {
            seen = out[i].dev == primaries[p].dev;
        }
        unsigned int flags = 0;
        int active = 0;
        if (!seen && CUDA_FIND_ENTRY(cuda_library_entry, cuDevicePrimaryCtxGetState) != NULL &&
            CUDA_OVERRIDE_CALL(cuda_library_entry, cuDevicePrimaryCtxGetState,
                               primaries[p].dev, &flags, &active) == CUDA_SUCCESS && active) {
            out[n++] = primaries[p];
        }
    }
    return n;
}

/* The part of an eager library one context on dev receives.  A device the
 * load did not reach (it had no context then) gets the part measured on
 * another device: each context holds the same code and globals.  Called with
 * module_list_mutex.  first is set if e is the library's first entry, so each
 * library is counted once. */
static size_t eager_part_locked(const module_eager_lib_t *e, CUdevice dev, int *first) {
    *first = 1;
    for (const module_eager_lib_t *p = module_eager_libs; p != e; p = p->next) {
        if (p->handle == e->handle) {
            *first = 0;
            break;
        }
    }
    size_t part = 0;
    for (const module_eager_lib_t *p = module_eager_libs; p != NULL; p = p->next) {
        if (p->handle != e->handle) {
            continue;
        }
        if (p->dev == dev) {
            return p->part;
        }
        if (part == 0) {
            part = p->part;
        }
    }
    return part;
}

/* Records for the eager libraries a new context on dev will receive, taken
 * before it is created so its charge can always be refunded.  With eager
 * loading the caller holds module_load_lock from here until
 * module_context_placed, so no library is loaded or unloaded in between.
 * Returns 0 if they cannot be allocated. */
int module_context_reserve(CUdevice dev, void **records) {
    *records = NULL;
    size_t count = 0;
    lock_module_list();
    for (module_eager_lib_t *e = module_eager_libs; e != NULL; e = e->next) {
        int first;
        size_t part = eager_part_locked(e, dev, &first);
        count += first && part > 0;
    }
    pthread_mutex_unlock(&module_list_mutex);
    module_alloc_entry_t *list = NULL;
    for (size_t i = 0; i < count; i++) {
        module_alloc_entry_t *entry = malloc(sizeof(*entry));
        if (entry == NULL) {
            module_context_unreserve(list);
            return 0;
        }
        entry->next = list;
        list = entry;
    }
    *records = list;
    return 1;
}

void module_context_unreserve(void *records) {
    module_alloc_entry_t *list = records;
    while (list != NULL) {
        module_alloc_entry_t *next = list->next;
        free(list);
        list = next;
    }
}

/* A context created on dev receives every eager library already loaded
 * there.  The memory is in place, so each library's part is charged even
 * past the limit, under the new context so its teardown refunds it.  Uses
 * and frees records from module_context_reserve. */
void module_context_placed(CUcontext ctx, cuuint64_t id, CUdevice dev, void *records) {
    module_alloc_entry_t *spare = records;
    if (ctx == NULL) {
        module_context_unreserve(spare);
        return;
    }
    no_cancel_enter();
    lock_module_list();
    for (module_eager_lib_t *e = module_eager_libs; e != NULL; e = e->next) {
        int first;
        size_t part = eager_part_locked(e, dev, &first);
        if (!first || part == 0) {
            continue;
        }
        module_alloc_entry_t *entry = spare;
        if (entry == NULL) {
            /* module_context_reserve counted under the same load lock, so
             * this is not reached; never charge without a record. */
            LOG_WARN("no reserved record for a library placed in a new context on dev=%d", dev);
            continue;
        }
        spare = entry->next;
        charge_resident(dev, part);
        entry->handle = e->handle;
        entry->ctx = ctx;
        entry->ctx_id = id;
        entry->dev = dev;
        entry->size = part;
        entry->next = module_alloc_list;
        module_alloc_list = entry;
    }
    pthread_mutex_unlock(&module_list_mutex);
    no_cancel_leave();
    module_context_unreserve(spare);
}

void module_pending_set(CUdevice dev, CUmodule handle, const void *kernel, CUcontext ctx,
                        cuuint64_t ctx_id, int every_context, int64_t before, void *record) {
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        free(record);
        return;
    }
    /* Keyed like the record it becomes, so a green context's teardown does
     * not drop memory its primary context still holds. */
    memory_owner_context(&ctx, &ctx_id);
    lock_module_list();
    module_alloc_entry_t *old = module_pending[dev].record;
    module_pending[dev] = (module_pending_t){1, handle, kernel, ctx, ctx_id, every_context,
                                             before, (module_alloc_entry_t *)record};
    pthread_mutex_unlock(&module_list_mutex);
    free(old);
}

size_t module_pending_resolve(CUdevice dev, int64_t now) {
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        return 0;
    }
    lock_module_list();
    module_pending_t p = module_pending[dev];
    memset(&module_pending[dev], 0, sizeof(module_pending[dev]));
    pthread_mutex_unlock(&module_list_mutex);
    if (!p.active) {
        return 0;
    }
    size_t size = now > p.before ? (size_t)(now - p.before) : 0;
    if (size > 0 && p.every_context) {
        if (p.ctx == NULL) {
            /* The context the load ran in is gone; charge through another. */
            module_live_ctx_t live[CUDA_DEVICE_MAX_COUNT];
            size_t n = module_live_contexts(-1, live, CUDA_DEVICE_MAX_COUNT);
            for (size_t i = 0; i < n && p.ctx == NULL; i++) {
                if (live[i].dev == dev) {
                    p.ctx = live[i].ctx;
                    p.ctx_id = live[i].id;
                }
            }
        }
        if (p.ctx == NULL ||
            module_charge_library_resident(p.handle, p.ctx, p.ctx_id, dev, size) != CUDA_SUCCESS) {
            size = 0;
        }
    } else if (size > 0 && p.handle == NULL) {
        /* Without an entry the charge stays until the process exits. */
        module_prepare_limit_entry(p.ctx, p.ctx_id, dev);
        module_adjust_graph_reserve(p.ctx, p.ctx_id, dev, (int64_t)size);
    } else if (size > 0) {
        if (module_record(p.handle, p.ctx, p.ctx_id, dev, size, 1, p.record) != CUDA_SUCCESS) {
            size = 0;
        }
        p.record = NULL;
    }
    free(p.record);
    if (size == 0 && now > p.before) {
        LOG_WARN("cannot record %zu bytes placed earlier on dev=%d",
                 (size_t)(now - p.before), dev);
    }
    if (p.kernel != NULL) {
        module_kernel_mark_used(p.kernel, p.ctx);
    }
    return size;
}

/* Drops the pending placement of handle, or of a context that is gone.
 * Called with module_list_mutex; returns the record to free. */
static module_alloc_entry_t *drop_pending_locked(CUmodule handle, CUcontext ctx,
                                                 cuuint64_t ctx_id) {
    module_alloc_entry_t *freed = NULL;
    for (int d = 0; d < CUDA_DEVICE_MAX_COUNT; d++) {
        module_pending_t *p = &module_pending[d];
        if (!p->active) {
            continue;
        }
        if (handle != NULL && p->handle == handle) {
            p->active = 0;
        } else if (ctx != NULL && p->ctx == ctx && p->ctx_id == ctx_id) {
            if (p->every_context) {
                /* The library is still in the device's other contexts. */
                p->ctx = NULL;
                continue;
            }
            p->active = 0;
        } else {
            continue;
        }
        if (p->record != NULL) {
            p->record->next = freed;
            freed = p->record;
            p->record = NULL;
        }
    }
    return freed;
}

static void free_records(module_alloc_entry_t *list) {
    while (list != NULL) {
        module_alloc_entry_t *next = list->next;
        free(list);
        list = next;
    }
}

/* Refunds every charge recorded under handle.  A module has one; a library
 * has one for its load, or one per context for an eager load, plus one per
 * context it was lazily placed in. */

int module_prepare_limit_entry(CUcontext ctx, cuuint64_t ctx_id, CUdevice dev) {
    memory_owner_context(&ctx, &ctx_id);
    if (ctx == NULL || dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        return 0;
    }
    module_alloc_entry_t *fresh = malloc(sizeof(*fresh));
    int ret = 0;
    lock_module_list();
    if (find_limit_entry_locked(ctx, ctx_id, dev) == NULL) {
        if (fresh == NULL) {
            ret = -1;
        } else {
            fresh->handle = NULL;
            fresh->ctx = ctx;
            fresh->ctx_id = ctx_id;
            fresh->dev = dev;
            fresh->size = 0;
            fresh->heap = 0;
            fresh->heap_charged_limit = 0;
            fresh->heap_limit_unread = 0;
            fresh->heap_held = 0;
            fresh->graph_held = 0;
            fresh->next = module_alloc_list;
            module_alloc_list = fresh;
            fresh = NULL;
        }
    }
    pthread_mutex_unlock(&module_list_mutex);
    free(fresh);
    return ret;
}

void module_teardown_begin(void) {
    __atomic_add_fetch(&ctx_teardown_active, 1, __ATOMIC_SEQ_CST);
    __atomic_add_fetch(&ctx_teardown_gen, 1, __ATOMIC_SEQ_CST);
}

void module_teardown_end(void) {
    __atomic_add_fetch(&ctx_teardown_gen, 1, __ATOMIC_SEQ_CST);
    __atomic_sub_fetch(&ctx_teardown_active, 1, __ATOMIC_SEQ_CST);
}

uint64_t module_teardown_snapshot(void) {
    /* A teardown under way reads as 0, which never equals a reading taken
     * with none under way, so it counts as overlapping. */
    if (__atomic_load_n(&ctx_teardown_active, __ATOMIC_SEQ_CST) > 0) {
        return 0;
    }
    return __atomic_load_n(&ctx_teardown_gen, __ATOMIC_SEQ_CST) | UINT64_C(1) << 63;
}

void module_release_unloaded(CUmodule handle) {
    if (handle == NULL) {
        return;
    }
    module_alloc_entry_t *detached = NULL;
    /* An unlinked entry must reach its refund in lock_shrreg. */
    no_cancel_enter();
    lock_module_list();
    module_alloc_entry_t *dropped = drop_pending_locked(handle, NULL, 0);
    for (module_eager_lib_t **ep = &module_eager_libs; *ep != NULL;) {
        module_eager_lib_t *e = *ep;
        if (e->handle == handle) {
            *ep = e->next;
            free(e);
        } else {
            ep = &e->next;
        }
    }
    module_alloc_entry_t **pp = &module_alloc_list;
    while (*pp != NULL) {
        module_alloc_entry_t *cur = *pp;
        if (cur->handle == handle) {
            *pp = cur->next;
            cur->next = detached;
            detached = cur;
        } else {
            pp = &cur->next;
        }
    }
    pthread_mutex_unlock(&module_list_mutex);
    free_records(dropped);

    while (detached != NULL) {
        module_alloc_entry_t *next = detached->next;
        release_entry_memory(detached);
        free(detached);
        detached = next;
    }
    no_cancel_leave();
}

/* Returns 0 if kernel is not tracked because its entry cannot be allocated. */
int module_kernel_register(const void *kernel, const void *library) {
    if (kernel == NULL || library == NULL) {
        return 0;
    }
    module_kernel_entry_t *fresh = malloc(sizeof(*fresh));
    if (fresh != NULL) {
        memset(fresh, 0, sizeof(*fresh));
    }
    int tracked = 1;
    lock_module_list();
    module_kernel_entry_t **head = &module_kernels[module_kernel_bucket(kernel)];
    module_kernel_entry_t *cur = *head;
    while (cur != NULL && cur->kernel != kernel) {
        cur = cur->next;
    }
    if (cur != NULL) {
        if (cur->library != library) {
            cur->library = library;
            atomic_fetch_add(&module_kernel_gen, 1);
        }
    } else if (fresh != NULL) {
        fresh->kernel = kernel;
        fresh->library = library;
        fresh->next = *head;
        *head = fresh;
        fresh = NULL;
        atomic_fetch_add(&module_kernel_count, 1);
        atomic_fetch_add(&module_kernel_gen, 1);
    } else {
        tracked = 0;
    }
    pthread_mutex_unlock(&module_list_mutex);
    free(fresh);
    return tracked;
}

int module_kernels_tracked(void) {
    return atomic_load(&module_kernel_count) != 0;
}

uint64_t module_kernel_generation(void) {
    return atomic_load(&module_kernel_gen);
}

/* A kernel used in a green context is placed in its primary context, so its
 * uses are kept under the context that owns the memory, like its charge. */
static void kernel_use_owner(CUcontext *ctx) {
    cuuint64_t id = graph_context_id(*ctx);
    memory_owner_context(ctx, &id);
}

/* Returns 0 if kernel was used in ctx, 1 if not or if its use still waits
 * for the sample that charges it. */
int module_kernel_unused(const void *kernel, CUcontext ctx, const void **library) {
    if (kernel == NULL || ctx == NULL || atomic_load(&module_kernel_count) == 0) {
        return 0;
    }
    kernel_use_owner(&ctx);
    int unused = 0;
    lock_module_list();
    module_kernel_entry_t *cur = module_kernels[module_kernel_bucket(kernel)];
    while (cur != NULL && cur->kernel != kernel) {
        cur = cur->next;
    }
    if (cur != NULL) {
        module_kernel_use_t *use = cur->used;
        while (use != NULL && use->ctx != ctx) {
            use = use->next;
        }
        if (use == NULL || use->pending) {
            unused = 1;
            if (library != NULL) {
                *library = cur->library;
            }
        }
    }
    pthread_mutex_unlock(&module_list_mutex);
    return unused;
}

static void mark_kernel_use(const void *kernel, CUcontext ctx, int pending) {
    if (kernel == NULL || ctx == NULL) {
        return;
    }
    kernel_use_owner(&ctx);
    module_kernel_use_t *use = malloc(sizeof(*use));
    lock_module_list();
    module_kernel_entry_t *cur = module_kernels[module_kernel_bucket(kernel)];
    while (cur != NULL && cur->kernel != kernel) {
        cur = cur->next;
    }
    if (cur != NULL) {
        module_kernel_use_t *old = cur->used;
        while (old != NULL && old->ctx != ctx) {
            old = old->next;
        }
        if (old != NULL) {
            old->pending = pending;
        } else if (use != NULL) {
            use->ctx = ctx;
            use->pending = pending;
            use->next = cur->used;
            cur->used = use;
            use = NULL;
        }
    }
    pthread_mutex_unlock(&module_list_mutex);
    free(use);
}

void module_kernel_mark_used(const void *kernel, CUcontext ctx) {
    mark_kernel_use(kernel, ctx, 0);
}

void module_kernel_mark_pending(const void *kernel, CUcontext ctx) {
    mark_kernel_use(kernel, ctx, 1);
}

void module_library_unloaded(const void *library) {
    if (library == NULL) {
        return;
    }
    lock_module_list();
    for (size_t i = 0; i < MODULE_KERNEL_BUCKETS; i++) {
        module_kernel_entry_t **pp = &module_kernels[i];
        while (*pp != NULL) {
            module_kernel_entry_t *cur = *pp;
            if (cur->library == library) {
                *pp = cur->next;
                free_kernel_entry(cur);
                atomic_fetch_sub(&module_kernel_count, 1);
            } else {
                pp = &cur->next;
            }
        }
    }
    atomic_fetch_add(&module_kernel_gen, 1);
    pthread_mutex_unlock(&module_list_mutex);
    module_release_unloaded((CUmodule)library);
}

/* A destroyed context loses everything placed in it, so the next use of a
 * kernel in a new context at the same address is a first use again. */
static void forget_kernel_uses_locked(CUcontext ctx) {
    atomic_fetch_add(&module_kernel_gen, 1);
    if (atomic_load(&module_kernel_count) == 0) {
        return;
    }
    for (size_t i = 0; i < MODULE_KERNEL_BUCKETS; i++) {
        for (module_kernel_entry_t *cur = module_kernels[i]; cur != NULL; cur = cur->next) {
            module_kernel_use_t **pp = &cur->used;
            while (*pp != NULL) {
                module_kernel_use_t *use = *pp;
                if (use->ctx == ctx) {
                    *pp = use->next;
                    free(use);
                } else {
                    pp = &use->next;
                }
            }
        }
    }
}

void module_context_created(CUcontext ctx, CUdevice dev) {
    if (ctx == NULL) {
        return;
    }
    module_ctx_t *entry = malloc(sizeof(*entry));
    if (entry == NULL) {
        /* An eager load then charges this context's part to the context
         * it ran in, which only refunds it later. */
        return;
    }
    entry->ctx = ctx;
    entry->id = graph_context_id(ctx);
    entry->dev = dev;
    lock_module_list();
    entry->next = module_created_ctxs;
    module_created_ctxs = entry;
    pthread_mutex_unlock(&module_list_mutex);
}

void module_context_destroyed(CUcontext ctx, cuuint64_t id) {
    if (ctx == NULL) {
        return;
    }
    module_alloc_entry_t *detached = NULL;
    no_cancel_enter();
    lock_module_list();
    for (module_ctx_t **cp = &module_created_ctxs; *cp != NULL;) {
        module_ctx_t *c = *cp;
        if (c->ctx == ctx && c->id == id) {
            *cp = c->next;
            free(c);
        } else {
            cp = &c->next;
        }
    }
    module_alloc_entry_t **pp = &module_alloc_list;
    while (*pp != NULL) {
        module_alloc_entry_t *cur = *pp;
        if (cur->ctx == ctx && cur->ctx_id == id) {
            *pp = cur->next;
            cur->next = detached;
            detached = cur;
        } else {
            pp = &cur->next;
        }
    }
    forget_kernel_uses_locked(ctx);
    module_alloc_entry_t *dropped = drop_pending_locked(NULL, ctx, id);
    pthread_mutex_unlock(&module_list_mutex);
    free_records(dropped);

    while (detached != NULL) {
        module_alloc_entry_t *next = detached->next;
        release_entry_memory(detached);
        free(detached);
        detached = next;
    }
    no_cancel_leave();
}

void module_primary_context(CUdevice dev, CUcontext ctx) {
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        return;
    }
    cuuint64_t id = graph_context_id(ctx);
    lock_module_list();
    module_primary_ctx[dev] = ctx;
    module_primary_ctx_id[dev] = id;
    pthread_mutex_unlock(&module_list_mutex);
}

void module_primary_context_released(CUdevice dev, int reset) {
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        return;
    }
    lock_module_list();
    CUcontext ctx = module_primary_ctx[dev];
    cuuint64_t id = module_primary_ctx_id[dev];
    if (!reset) {
        module_primary_ctx[dev] = NULL;
        module_primary_ctx_id[dev] = 0;
    }
    pthread_mutex_unlock(&module_list_mutex);

    module_context_destroyed(ctx, id);
    if (reset && ctx != NULL) {
        module_primary_context(dev, ctx);
    }
}
