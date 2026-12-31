#include <sched.h>

#include "include/libcuda_hook.h"
#include "include/libvgpu.h"
#include "allocator/allocator.h"
#include "multiprocess/multiprocess_memory_limit.h"

extern size_t context_size;
void size_primary_context_lazily(int cudadev);


/* Serialize primary-context lifetimes with their bookkeeping per device. */
static pthread_mutex_t primary_context_mutex[CUDA_DEVICE_MAX_COUNT];
static pthread_once_t primary_context_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t legacy_context_mutex = PTHREAD_MUTEX_INITIALIZER;

/** Serialize context reuse on drivers without native context IDs. */
static pthread_mutex_t *legacy_context_lock(void) {
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuCtxGetId) != NULL) return NULL;
    pthread_mutex_lock(&legacy_context_mutex);
    return &legacy_context_mutex;
}

/** Initialize the per-device primary-context lifetime mutexes. */
static void primary_context_locks_init(void) {
    for (int dev = 0; dev < CUDA_DEVICE_MAX_COUNT; dev++)
        pthread_mutex_init(&primary_context_mutex[dev], NULL);
}

/** Lock a valid device's primary-context lifetime bookkeeping. */
static pthread_mutex_t *primary_context_lock(CUdevice dev) {
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) return NULL;
    pthread_once(&primary_context_once, primary_context_locks_init);
    pthread_mutex_lock(&primary_context_mutex[dev]);
    return &primary_context_mutex[dev];
}

typedef struct {
    pthread_mutex_t *legacy;
    pthread_mutex_t *guard;
} primary_context_locks_t;

/** Take both lifetime locks in the fixed legacy-then-device order. */
static void lock_primary_context(CUdevice dev, primary_context_locks_t *locks) {
    locks->legacy = legacy_context_lock();
    locks->guard = primary_context_lock(dev);
}

/** pthread_cleanup handler, so a cancelled call does not keep the locks. */
static void unlock_primary_context(void *arg) {
    primary_context_locks_t *locks = arg;

    if (locks->guard != NULL) pthread_mutex_unlock(locks->guard);
    if (locks->legacy != NULL) pthread_mutex_unlock(locks->legacy);
}

/* Unlocks the mutex arg points to, if any; used for other context locks too. */
static void unlock_legacy_context_cleanup(void *arg) {
    pthread_mutex_t *legacy = arg;
    if (legacy != NULL) pthread_mutex_unlock(legacy);
}

static void leave_ctx_memory_op_cleanup(void *unused) {
    (void)unused;
    memory_op_leave();
}

/* arg is NULL, or points to a flag that says whether the teardown began. */
static void end_teardown_cleanup(void *arg) {
    if (arg == NULL || *(int *)arg) module_teardown_end();
}

/* A context from cuCtxCreate holds device memory like the primary context,
 * so it is charged context_size until the driver frees it: on cuCtxDestroy,
 * or on the cuCtxDetach that drops its last reference. */
typedef struct created_context {
    CUcontext ctx;
    cuuint64_t id;  /* graph_context_id: tells a reused handle from the old context */
    int dev;
    size_t size;
    int refs;  /* the driver's usage count: 1 from cuCtxCreate, +1 per cuCtxAttach */
    /* Records for the eager libraries the new context receives, reserved
     * before it is created (module_context_reserve). */
    void *module_records;
    struct created_context *next;
} created_context_t;

static created_context_t *created_contexts;
static pthread_mutex_t created_context_mutex = PTHREAD_MUTEX_INITIALIZER;

/* Held across cuCtxAttach and cuCtxDetach with their count updates, so two
 * detaches cannot both read a count of 2 and neither refund the context. */
static pthread_mutex_t created_context_ref_mutex = PTHREAD_MUTEX_INITIALIZER;

/* context_size is the process's usage at its first NVML sample. Contexts
 * created while it is still 0 are created and sampled one at a time, so the
 * sample sees only one context. Returns the lock to release, or NULL. */
static pthread_mutex_t first_context_sizing_mutex = PTHREAD_MUTEX_INITIALIZER;

static pthread_mutex_t *first_context_sizing_lock(void) {
    if (context_size != 0) return NULL;
    pthread_mutex_lock(&first_context_sizing_mutex);
    return &first_context_sizing_mutex;
}

/* Refunds that missed the slot, for destroyed contexts; retried later. */
static created_context_t *pending_refunds;

/* Adding or removing usage misses this process's slot only while another
 * process compacts the slot table, so retry, yielding to let it finish. */
#define CREATED_CONTEXT_USAGE_TRIES 1000

static int change_usage(int add, CUdevice dev, size_t size) {
    for (int i = 0; i < CREATED_CONTEXT_USAGE_TRIES; i++) {
        int ret = add ? add_gpu_device_memory_usage(getpid(), dev, size, 0)
                      : rm_gpu_device_memory_usage(getpid(), dev, size, 0);
        if (ret == 0) return 1;
        sched_yield();
    }
    return 0;
}

/* Retry the refunds that missed before. Called with created_context_mutex. */
static void retry_pending_refunds_locked(void) {
    created_context_t **link = &pending_refunds;
    while (*link != NULL) {
        created_context_t *entry = *link;
        if (rm_gpu_device_memory_usage(getpid(), entry->dev, entry->size, 0) == 0) {
            *link = entry->next;
            free(entry);
        } else {
            link = &entry->next;
        }
    }
}

/* Charge the created contexts recorded while their size was unknown (size
 * 0), now that context_size is known. Called with created_context_mutex. */
static void charge_unsized_locked(void) {
    if (context_size == 0) return;
    for (created_context_t *entry = created_contexts; entry != NULL; entry = entry->next) {
        if (entry->size == 0 && change_usage(1, entry->dev, context_size)) {
            entry->size = context_size;
        }
    }
}

static void charge_unsized_created_contexts(void) {
    if (context_size == 0) return;
    pthread_mutex_lock(&created_context_mutex);
    charge_unsized_locked();
    pthread_mutex_unlock(&created_context_mutex);
}

/* With eager loading a library load places the library in every live
 * context and splits its charge among them, so contexts are created and
 * destroyed only between loads: a new context's reserved records then match
 * the libraries it receives (module_context_reserve), and a load never
 * measures a context that was dropped from its split. Taken before any
 * other context lock. */
static int lock_module_loads(void) {
    if (!module_eager_loading()) return 0;
    module_load_lock();
    return 1;
}

static void unlock_module_loads_cleanup(void *arg) {
    int *locked = arg;
    if (*locked) module_load_unlock();
    *locked = 0;
}

static void module_context_unreserve_cleanup(void *arg) {
    void **records = arg;
    module_context_unreserve(*records);
    *records = NULL;
}

static void free_entry_cleanup(void *arg) {
    created_context_t **entry = arg;
    if (*entry != NULL) module_context_unreserve((*entry)->module_records);
    free(*entry);
    *entry = NULL;
}

/* Charge a new context. entry is allocated before the context is created,
 * so a live context is never left untracked by a failed allocation; it is
 * consumed here (stored or freed). */
static void charge_created_context(CUcontext ctx, cuuint64_t id, CUdevice dev,
                                   created_context_t *entry) {
    size_t size;

    if (ctx == NULL || dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        free(entry);
        return;
    }
    if (context_size == 0) size_primary_context_lazily(dev);
    size = context_size;
    if (size == 0) {
        /* The size is not known yet: record the context uncharged, so the
         * first sizing that succeeds charges it. */
        pthread_mutex_lock(&created_context_mutex);
        if (entry != NULL) {
            entry->ctx = ctx;
            entry->id = id;
            entry->dev = dev;
            entry->size = 0;
            entry->refs = 1;
            entry->next = created_contexts;
            created_contexts = entry;
        }
        pthread_mutex_unlock(&created_context_mutex);
        return;
    }
    if (!change_usage(1, dev, size)) {
        /* Only a charge that was taken may be refunded later. */
        LOG_WARN("failed to charge context %p on dev=%d", (void *)ctx, dev);
        free(entry);
        return;
    }
    pthread_mutex_lock(&created_context_mutex);
    retry_pending_refunds_locked();
    charge_unsized_locked();
    if (entry == NULL) {
        /* No record to refund from: the charge stays until exit. */
        LOG_WARN("no memory to track context %p on dev=%d", (void *)ctx, dev);
    } else {
        entry->ctx = ctx;
        entry->id = id;
        entry->dev = dev;
        entry->size = size;
        entry->refs = 1;
        entry->next = created_contexts;
        created_contexts = entry;
    }
    pthread_mutex_unlock(&created_context_mutex);
}

static void uncharge_created_context(CUcontext ctx, cuuint64_t id) {
    created_context_t *entry = NULL;

    pthread_mutex_lock(&created_context_mutex);
    retry_pending_refunds_locked();
    for (created_context_t **link = &created_contexts; *link != NULL; link = &(*link)->next) {
        if ((*link)->ctx == ctx && (*link)->id == id) {
            entry = *link;
            *link = entry->next;
            break;
        }
    }
    pthread_mutex_unlock(&created_context_mutex);
    /* A context recorded before its size was known was never charged. */
    if (entry == NULL || entry->size == 0 || change_usage(0, entry->dev, entry->size)) {
        free(entry);
        return;
    }
    /* Keep the refund for a later create or destroy to retry. */
    LOG_WARN("failed to refund context %p on dev=%d; will retry", (void *)ctx, entry->dev);
    entry->ctx = NULL;
    pthread_mutex_lock(&created_context_mutex);
    entry->next = pending_refunds;
    pending_refunds = entry;
    pthread_mutex_unlock(&created_context_mutex);
}

/* The usage count of a charged created context, or 0 when it is not one. */
static int created_context_refs(CUcontext ctx, cuuint64_t id) {
    int refs = 0;
    pthread_mutex_lock(&created_context_mutex);
    for (created_context_t *entry = created_contexts; entry != NULL; entry = entry->next) {
        if (entry->ctx == ctx && entry->id == id) {
            refs = entry->refs;
            break;
        }
    }
    pthread_mutex_unlock(&created_context_mutex);
    return refs;
}

/* Follow cuCtxAttach (+1) and a cuCtxDetach that leaves the context alive (-1). */
static void created_context_add_ref(CUcontext ctx, cuuint64_t id, int delta) {
    pthread_mutex_lock(&created_context_mutex);
    for (created_context_t *entry = created_contexts; entry != NULL; entry = entry->next) {
        if (entry->ctx == ctx && entry->id == id) {
            entry->refs += delta;
            break;
        }
    }
    pthread_mutex_unlock(&created_context_mutex);
}

int created_context_on(int dev) {
    int found = 0;
    pthread_mutex_lock(&created_context_mutex);
    for (created_context_t *entry = created_contexts; entry != NULL && !found; entry = entry->next)
        found = entry->dev == dev;
    pthread_mutex_unlock(&created_context_mutex);
    return found;
}

/* Successful retains minus releases through this hook, per device. */
static int primary_context_retains[CUDA_DEVICE_MAX_COUNT];

void reset_primary_context_retains(void) {
    for (int dev = 0; dev < CUDA_DEVICE_MAX_COUNT; dev++) {
        __atomic_store_n(&primary_context_retains[dev], 0, __ATOMIC_RELAXED);
        ctx_activate[dev] = 0;
    }
}

static int primary_context_active(CUdevice dev) {
    unsigned int flags = 0;
    int active = 0;

    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuDevicePrimaryCtxGetState,
                              dev, &flags, &active) == CUDA_SUCCESS && active;
}

/* Another reference stays after this release, so the driver only counts.
 * The count is read before the locks, so two releases at the same time can
 * both look non-final, and a release through a symbol this hook does not
 * see leaves the count too high. Either way one release skips a permit. */
static int primary_context_release_is_final(CUdevice dev) {
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) return 1;
    return __atomic_load_n(&primary_context_retains[dev], __ATOMIC_RELAXED) <= 1;
}

CUresult cuDevicePrimaryCtxGetState( CUdevice dev, unsigned int* flags, int* active ){
    LOG_DEBUG("into cuDevicePrimaryCtxGetState dev=%d",dev);
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuDevicePrimaryCtxGetState,dev,flags,active);
    return res;
}

/** Retain a primary context and register its lifetime for graph accounting. */
CUresult cuDevicePrimaryCtxRetain(CUcontext *pctx, CUdevice dev) {
    ensure_hostpid();
    int lease_fd = -1;
    primary_context_locks_t locks;
    CUresult res;
    // Retaining an active context only takes a reference; skip the permit.
    // If another thread drops the last reference meanwhile, this retain
    // creates the context without a permit. Admission is best effort.
    // The permit comes before the locks, so no thread waits for the broker
    // while it holds a lock that other threads of this process need.
    if (driver_admission_enabled() && !primary_context_active(dev)) {
        lease_fd = driver_admission_acquire(HOSTPID_DRIVER_ADMISSION_RETAIN);
    }
    pthread_cleanup_push(driver_admission_cleanup, &lease_fd);
    int loads_locked = lock_module_loads();
    pthread_cleanup_push(unlock_module_loads_cleanup, &loads_locked);
    lock_primary_context(dev, &locks);
    pthread_cleanup_push(unlock_primary_context, &locks);
    memory_op_enter();
    pthread_cleanup_push(leave_ctx_memory_op_cleanup, NULL);
    pthread_mutex_t *sizing = first_context_sizing_lock();
    pthread_cleanup_push(unlock_legacy_context_cleanup, sizing);
    LOG_INFO("dev=%d context_size=%ld", dev, context_size);
    /* A retain that creates the primary context also places every eager
     * library already loaded on dev in it. */
    int creates = !primary_context_active(dev);
    void *module_records = NULL;
    pthread_cleanup_push(module_context_unreserve_cleanup, &module_records);
    //for Initialization only
    int reserve_failed = creates && !module_context_reserve(dev, &module_records);
    if (reserve_failed) {
        res = CUDA_ERROR_OUT_OF_MEMORY;
    } else {
        res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuDevicePrimaryCtxRetain,pctx,dev);
    }
    driver_admission_release(&lease_fd);
    if (res == CUDA_SUCCESS) {
        graph_primary_context(dev, *pctx);
        module_primary_context(dev, *pctx);
        if (creates) {
            module_context_placed(*pctx, graph_context_id(*pctx), dev, module_records);
            module_records = NULL;
        }
        array_primary_context(dev, *pctx);
        chunk_primary_context(dev, *pctx);
        if (dev >= 0 && dev < CUDA_DEVICE_MAX_COUNT)
            __atomic_add_fetch(&primary_context_retains[dev], 1, __ATOMIC_RELAXED);
    }
    if (res == CUDA_SUCCESS && context_size == 0) {
        size_primary_context_lazily(dev);
        charge_unsized_created_contexts();
    }
    /* Only a retain that succeeded holds a context to charge. */
    if (res == CUDA_SUCCESS && dev >= 0 && dev < CUDA_DEVICE_MAX_COUNT) {
        // Marked charged only once the charge is in: a retain that could
        // not charge leaves it to the next one, and no release refunds it.
        if (ctx_activate[dev] == 0 && context_size > 0 &&
            change_usage(1, dev, context_size)) {
            ctx_activate[dev] = 1;
        }
    }
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    return res;
}



CUresult cuDevicePrimaryCtxSetFlags_v2( CUdevice dev, unsigned int  flags ){
    LOG_DEBUG("into cuDevicePrimaryCtxSetFlags dev=%d flags=%d",dev,flags);
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuDevicePrimaryCtxSetFlags_v2,dev,flags);
}

typedef CUresult (*primary_teardown_fn)(CUdevice dev);

/** Release a primary context and retire graph accounting once it becomes inactive.
 * driver_release is the driver entry point the caller asked for. */
static CUresult release_primary_context(CUdevice dev, primary_teardown_fn driver_release) {
    int lease_fd = -1;
    primary_context_locks_t locks;
    CUresult res;
    // Only the final release destroys the context. A wrong count only
    // decides whether this call takes a permit; the call never fails.
    if (primary_context_release_is_final(dev)) {
        lease_fd = driver_admission_acquire(HOSTPID_DRIVER_ADMISSION_RELEASE);
    }
    pthread_cleanup_push(driver_admission_cleanup, &lease_fd);
    int loads_locked = lock_module_loads();
    pthread_cleanup_push(unlock_module_loads_cleanup, &loads_locked);
    lock_primary_context(dev, &locks);
    pthread_cleanup_push(unlock_primary_context, &locks);
    memory_op_enter();
    pthread_cleanup_push(leave_ctx_memory_op_cleanup, NULL);
    // Retains and releases through this hook change the count under the
    // device lock, so a count above one here means another reference stays
    // and the driver frees nothing. Only a release that may free the context
    // is marked as a teardown, which makes limit changes that overlap it go
    // unmeasured.
    int tearing_down = primary_context_release_is_final(dev);
    if (tearing_down) module_teardown_begin();
    pthread_cleanup_push(end_teardown_cleanup, &tearing_down);
    graph_primary_context_prepare_release(dev);
    res = driver_release(dev);
    driver_admission_release(&lease_fd);
    if (res == CUDA_SUCCESS) {
        unsigned int flags;
        int active;
        // The device lock is held, so this check and decrement do not race.
        if (dev >= 0 && dev < CUDA_DEVICE_MAX_COUNT &&
            __atomic_load_n(&primary_context_retains[dev], __ATOMIC_RELAXED) > 0)
            __atomic_sub_fetch(&primary_context_retains[dev], 1, __ATOMIC_RELAXED);
        // Keep the charge while the context lives, so a release that
        // leaves another reference does not uncount it.
        if (CUDA_OVERRIDE_CALL(cuda_library_entry, cuDevicePrimaryCtxGetState, dev,
                               &flags, &active) == CUDA_SUCCESS && !active) {
            if (dev >= 0 && dev < CUDA_DEVICE_MAX_COUNT && ctx_activate[dev] == 1 &&
                change_usage(0, dev, context_size)) {
                ctx_activate[dev] = 0;
            }
            graph_primary_context_released(dev, 0);
            module_primary_context_released(dev, 0);
            array_primary_context_released(dev, 0);
            chunk_primary_context_released(dev, 0);
        }
    }
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    return res;
}


CUresult cuDevicePrimaryCtxRelease_v2(CUdevice dev) {
    return release_primary_context(
        dev, (primary_teardown_fn)CUDA_FIND_ENTRY(cuda_library_entry, cuDevicePrimaryCtxRelease_v2));
}


/* Reset a primary context and retire its previous accounting generation.
 * legacy is the driver's pre-11.0 cuDevicePrimaryCtxReset, or NULL for _v2. */
static CUresult reset_primary_context(CUdevice dev, primary_teardown_fn legacy) {
    int lease_fd = -1;
    primary_context_locks_t locks;
    CUresult res;
    // Resetting an active context tears it down like a final release, so it
    // takes the release permit; cudaDeviceReset comes here, not through
    // release. An inactive context has nothing to tear down. Like retain,
    // the check is before the locks, so admission is best effort.
    if (driver_admission_enabled() && primary_context_active(dev)) {
        lease_fd = driver_admission_acquire(HOSTPID_DRIVER_ADMISSION_RELEASE);
    }
    pthread_cleanup_push(driver_admission_cleanup, &lease_fd);
    int loads_locked = lock_module_loads();
    pthread_cleanup_push(unlock_module_loads_cleanup, &loads_locked);
    lock_primary_context(dev, &locks);
    pthread_cleanup_push(unlock_primary_context, &locks);
    memory_op_enter();
    pthread_cleanup_push(leave_ctx_memory_op_cleanup, NULL);
    module_teardown_begin();
    pthread_cleanup_push(end_teardown_cleanup, NULL);
    graph_primary_context_prepare_release(dev);
    if (legacy != NULL) {
        res = legacy(dev);
    } else {
        res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuDevicePrimaryCtxReset_v2, dev);
    }
    driver_admission_release(&lease_fd);
    // The _v2 reset keeps the driver's retain count, so releases after it
    // count down as before. The legacy reset clears it.
    if (res == CUDA_SUCCESS) {
        if (legacy != NULL && dev >= 0 && dev < CUDA_DEVICE_MAX_COUNT)
            __atomic_store_n(&primary_context_retains[dev], 0, __ATOMIC_RELAXED);
        // The reset destroys the context itself, which then holds no memory
        // until a retain brings it back; that retain charges it again. A
        // refund that fails keeps the charge, so the retain adds nothing.
        if (dev >= 0 && dev < CUDA_DEVICE_MAX_COUNT && ctx_activate[dev] == 1 &&
            change_usage(0, dev, context_size)) {
            ctx_activate[dev] = 0;
        }
        graph_primary_context_released(dev, 1);
        module_primary_context_released(dev, 1);
        array_primary_context_released(dev, 1);
        chunk_primary_context_released(dev, 1);
    }
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    return res;
}

CUresult cuDevicePrimaryCtxReset_v2(CUdevice dev) {
    return reset_primary_context(dev, NULL);
}

/* The driver's legacy reset, as found by the last cuGetProcAddress for it. */
static primary_teardown_fn native_legacy_reset;

static CUresult legacy_primary_context_reset(CUdevice dev) {
    return reset_primary_context(dev, __atomic_load_n(&native_legacy_reset, __ATOMIC_ACQUIRE));
}

/* cudaDeviceReset looks up cuDevicePrimaryCtxReset for CUDA versions below
 * 11.0 and gets the driver's legacy entry point. Call that one, with the same
 * cleanup as cuDevicePrimaryCtxReset_v2, so the reset still refunds what the
 * context was charged. */
void *primary_context_reset_legacy(void *native) {
    if (native == NULL) return NULL;
    __atomic_store_n(&native_legacy_reset, (primary_teardown_fn)native, __ATOMIC_RELEASE);
    return (void *)legacy_primary_context_reset;
}


CUresult cuCtxGetDevice_v2(CUdevice *device, CUcontext ctx) {
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuCtxGetDevice_v2) == NULL)
        return CUDA_ERROR_NOT_SUPPORTED;
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetDevice_v2, device, ctx);
}

CUresult cuCtxGetDevice(CUdevice* device) {
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuCtxGetDevice,device);
    return res;
}

/** Create a context while serializing handle reuse on drivers without context IDs. */
CUresult cuCtxCreate_v2 ( CUcontext* pctx, unsigned int  flags, CUdevice dev ){
    ensure_hostpid();
    created_context_t *entry = malloc(sizeof(*entry));
    /* Without a record its charge could never be refunded. */
    if (entry == NULL) return CUDA_ERROR_OUT_OF_MEMORY;
    entry->module_records = NULL;
    CUresult res;
    /* Waiting at the memory-op gate can be cancelled; free the record then. */
    pthread_cleanup_push(free_entry_cleanup, &entry);
    int loads_locked = lock_module_loads();
    pthread_cleanup_push(unlock_module_loads_cleanup, &loads_locked);
    pthread_mutex_t *legacy = legacy_context_lock();
    LOG_DEBUG("into cuCtxCreate pctx=%p flags=%d dev=%d", pctx, flags, dev);
    /* Inside the memory-op gate, like a primary retain, so a module load
     * never samples the new context before it is charged. Waiting at the
     * gate can be cancelled, so the legacy lock needs its cleanup too. */
    pthread_cleanup_push(unlock_legacy_context_cleanup, legacy);
    memory_op_enter();
    pthread_cleanup_push(leave_ctx_memory_op_cleanup, NULL);
    pthread_mutex_t *sizing = first_context_sizing_lock();
    pthread_cleanup_push(unlock_legacy_context_cleanup, sizing);
    /* The new context receives every eager library already loaded on dev. */
    if (!module_context_reserve(dev, &entry->module_records)) {
        res = CUDA_ERROR_OUT_OF_MEMORY;
    } else {
        res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuCtxCreate_v2,pctx,flags,dev);
    }
    if (res == CUDA_SUCCESS) {
        module_context_created(*pctx, dev);
        module_context_placed(*pctx, graph_context_id(*pctx), dev, entry->module_records);
        entry->module_records = NULL;
        charge_created_context(*pctx, graph_context_id(*pctx), dev, entry);
        entry = NULL;
    }
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    return res;
}


/** Create a context with affinity parameters while guarding legacy handle reuse. */
CUresult cuCtxCreate_v3 ( CUcontext* pctx, CUexecAffinityParam* paramsArray, int  numParams, unsigned int  flags, CUdevice dev ){
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuCtxCreate_v3) == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    ensure_hostpid();
    created_context_t *entry = malloc(sizeof(*entry));
    /* Without a record its charge could never be refunded. */
    if (entry == NULL) return CUDA_ERROR_OUT_OF_MEMORY;
    entry->module_records = NULL;
    CUresult res;
    /* Waiting at the memory-op gate can be cancelled; free the record then. */
    pthread_cleanup_push(free_entry_cleanup, &entry);
    int loads_locked = lock_module_loads();
    pthread_cleanup_push(unlock_module_loads_cleanup, &loads_locked);
    pthread_mutex_t *legacy = legacy_context_lock();
    LOG_DEBUG("into cuCtxCreate_v3 pctx=%p paramsArray=%p numParams=%d flags=%d dev=%d",
              pctx, paramsArray, numParams, flags, dev);
    pthread_cleanup_push(unlock_legacy_context_cleanup, legacy);
    memory_op_enter();
    pthread_cleanup_push(leave_ctx_memory_op_cleanup, NULL);
    pthread_mutex_t *sizing = first_context_sizing_lock();
    pthread_cleanup_push(unlock_legacy_context_cleanup, sizing);
    /* The new context receives every eager library already loaded on dev. */
    if (!module_context_reserve(dev, &entry->module_records)) {
        res = CUDA_ERROR_OUT_OF_MEMORY;
    } else {
        res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuCtxCreate_v3,pctx,paramsArray,numParams,flags,dev);
    }
    if (res == CUDA_SUCCESS) {
        module_context_created(*pctx, dev);
        module_context_placed(*pctx, graph_context_id(*pctx), dev, entry->module_records);
        entry->module_records = NULL;
        charge_created_context(*pctx, graph_context_id(*pctx), dev, entry);
        entry = NULL;
    }
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    return res;
}


#if CUDA_VERSION >= 12040
/* A green context holds a reference on its device's primary context, and
 * the memory allocated in it lives until that primary context is torn down.
 * The driver takes the reference internally, where the primary-context
 * hooks never see it. So each green context also holds one taken through
 * cuDevicePrimaryCtxRetain: the primary context it brings up is charged,
 * and the release when the green context is destroyed refunds that context
 * and its memory once the context really goes away. */
typedef struct green_context {
    CUgreenCtx green;
    CUdevice dev;
    CUcontext ctx;
    cuuint64_t id;
    struct green_context *next;
} green_context_t;
static green_context_t *green_contexts;
static pthread_mutex_t green_context_mutex = PTHREAD_MUTEX_INITIALIZER;

/* Unlinks a green context's record. NULL if this hook did not create it. */
static green_context_t *take_green_context(CUgreenCtx green) {
    green_context_t **link, *entry = NULL;

    pthread_mutex_lock(&green_context_mutex);
    for (link = &green_contexts; *link != NULL; link = &(*link)->next) {
        if ((*link)->green == green) {
            entry = *link;
            *link = entry->next;
            break;
        }
    }
    pthread_mutex_unlock(&green_context_mutex);
    return entry;
}

static void put_green_context(green_context_t *entry) {
    pthread_mutex_lock(&green_context_mutex);
    entry->next = green_contexts;
    green_contexts = entry;
    pthread_mutex_unlock(&green_context_mutex);
}

static void free_green_entry_cleanup(void *arg) {
    green_context_t **entry = arg;
    free(*entry);
    *entry = NULL;
}

/* Drops a green context's primary reference. Once the green handle is gone
 * nothing else could release it, and it would keep the primary context and
 * its charges alive, so cancellation waits until the driver has released it. */
static void release_green_primary(CUdevice dev) {
    allocator_no_cancel_enter();
    CUresult res = cuDevicePrimaryCtxRelease_v2(dev);
    allocator_no_cancel_leave();
    if (res != CUDA_SUCCESS) {
        LOG_WARN("cuGreenCtx: releasing the primary context of device %d failed: %d", dev, res);
    }
}

typedef struct {
    green_context_t *entry;
    int destroyed;
} green_destroy_t;

/* Ends a green destroy, also when it is cancelled. A destroyed green context
 * drops its primary reference; the last one tears the primary context down
 * and refunds it and its memory. A green context the driver did not destroy
 * gets its record back. */
static void finish_green_destroy(void *arg) {
    green_destroy_t *pending = arg;
    green_context_t *entry = pending->entry;

    if (entry == NULL) return;
    pending->entry = NULL;
    if (!pending->destroyed) {
        put_green_context(entry);
        return;
    }
    chunk_green_context_destroyed(entry->ctx, entry->id);
    release_green_primary(entry->dev);
    free(entry);
}

/** Create a green context that holds a charged primary-context reference. */
CUresult cuGreenCtxCreate(CUgreenCtx *phCtx, CUdevResourceDesc desc, CUdevice dev, unsigned int flags) {
    LOG_DEBUG("into cuGreenCtxCreate dev=%d flags=%u", dev, flags);
    ensure_hostpid();
    /* No primary context to account for: the driver rejects the ordinal. */
    if (dev < 0 || dev >= CUDA_DEVICE_MAX_COUNT) {
        return CUDA_OVERRIDE_CALL(cuda_library_entry, cuGreenCtxCreate, phCtx, desc, dev, flags);
    }
    green_context_t *entry = malloc(sizeof(*entry));
    /* Without a record the primary reference could never be released. */
    if (entry == NULL) return CUDA_ERROR_OUT_OF_MEMORY;
    CUcontext primary;
    CUresult res;
    pthread_cleanup_push(free_green_entry_cleanup, &entry);
    res = cuDevicePrimaryCtxRetain(&primary, dev);
    if (res == CUDA_SUCCESS) {
        res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuGreenCtxCreate, phCtx, desc, dev, flags);
        if (res != CUDA_SUCCESS) {
            release_green_primary(dev);
        }
    }
    if (res == CUDA_SUCCESS) {
        entry->green = *phCtx;
        entry->dev = dev;
        entry->ctx = NULL;
        entry->id = 0;
        if (CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxFromGreenCtx, &entry->ctx, *phCtx) != CUDA_SUCCESS ||
            entry->ctx == NULL) {
            entry->ctx = NULL;
        } else {
            entry->id = graph_context_id(entry->ctx);
        }
        /* Memory allocated in a green context nobody can map to its primary
         * context would never be refunded by the teardown, so refuse it. */
        if (entry->ctx == NULL || chunk_green_context(entry->ctx, entry->id, dev) != 0) {
            CUDA_OVERRIDE_CALL(cuda_library_entry, cuGreenCtxDestroy, *phCtx);
            release_green_primary(dev);
            *phCtx = NULL;
            res = CUDA_ERROR_OUT_OF_MEMORY;
        } else {
            put_green_context(entry);
            entry = NULL;
        }
    }
    pthread_cleanup_pop(1);
    return res;
}

/** Retire completion tracking after a green context is destroyed. */
CUresult cuGreenCtxDestroy(CUgreenCtx green) {
    CUcontext ctx = NULL;
    CUresult res;
    CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxFromGreenCtx, &ctx, green);
    cuuint64_t id = graph_context_id(ctx);
    /* The record leaves the registry before the driver frees the handle, so
     * a create that gets the same handle back cannot have its record taken. */
    green_destroy_t pending = {take_green_context(green), 0};
    pthread_cleanup_push(finish_green_destroy, &pending);
    int loads_locked = lock_module_loads();
    pthread_cleanup_push(unlock_module_loads_cleanup, &loads_locked);
    memory_op_enter();
    pthread_cleanup_push(leave_ctx_memory_op_cleanup, NULL);
    module_teardown_begin();
    pthread_cleanup_push(end_teardown_cleanup, NULL);
    graph_context_prepare_destroy(ctx, id);
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuGreenCtxDestroy, green);
    pending.destroyed = res == CUDA_SUCCESS;
    if (res == CUDA_SUCCESS && ctx != NULL) {
        graph_context_destroyed(ctx, id);
        module_context_destroyed(ctx, id);
        array_context_destroyed(ctx, id);
    }
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    return res;
}
#endif

/** Create a context with creation parameters while guarding legacy handle reuse. */
CUresult cuCtxCreate_v4(CUcontext* pctx, CUctxCreateParams* ctxCreateParams, unsigned int flags, CUdevice dev) {
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuCtxCreate_v4) == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    ensure_hostpid();
    created_context_t *entry = malloc(sizeof(*entry));
    /* Without a record its charge could never be refunded. */
    if (entry == NULL) return CUDA_ERROR_OUT_OF_MEMORY;
    entry->module_records = NULL;
    CUresult res;
    /* Waiting at the memory-op gate can be cancelled; free the record then. */
    pthread_cleanup_push(free_entry_cleanup, &entry);
    int loads_locked = lock_module_loads();
    pthread_cleanup_push(unlock_module_loads_cleanup, &loads_locked);
    pthread_mutex_t *legacy = legacy_context_lock();
    LOG_DEBUG("into cuCtxCreate_v4 pctx=%p ctxCreateParams=%p flags=%d dev=%d", pctx, ctxCreateParams, flags, dev);
    pthread_cleanup_push(unlock_legacy_context_cleanup, legacy);
    memory_op_enter();
    pthread_cleanup_push(leave_ctx_memory_op_cleanup, NULL);
    pthread_mutex_t *sizing = first_context_sizing_lock();
    pthread_cleanup_push(unlock_legacy_context_cleanup, sizing);
    /* The new context receives every eager library already loaded on dev. */
    if (!module_context_reserve(dev, &entry->module_records)) {
        res = CUDA_ERROR_OUT_OF_MEMORY;
    } else {
        res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxCreate_v4, pctx, ctxCreateParams, flags, dev);
    }
    if (res == CUDA_SUCCESS) {
        module_context_created(*pctx, dev);
        module_context_placed(*pctx, graph_context_id(*pctx), dev, entry->module_records);
        entry->module_records = NULL;
        charge_created_context(*pctx, graph_context_id(*pctx), dev, entry);
        entry = NULL;
    }
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    return res;
}


typedef CUresult (*context_destroy_fn)(CUcontext ctx);

/** Destroy a context and retire graph charges for its recorded generation.
 * driver_destroy is the driver entry point the caller asked for. */
static CUresult destroy_context(CUcontext ctx, context_destroy_fn driver_destroy) {
    CUresult res;
    int loads_locked = lock_module_loads();
    pthread_cleanup_push(unlock_module_loads_cleanup, &loads_locked);
    pthread_mutex_t *legacy = legacy_context_lock();
    pthread_cleanup_push(unlock_legacy_context_cleanup, legacy);
    cuuint64_t id = graph_context_id(ctx);
    LOG_DEBUG("into cuCtxDestroy ctx=%p",ctx);
    memory_op_enter();
    pthread_cleanup_push(leave_ctx_memory_op_cleanup, NULL);
    module_teardown_begin();
    pthread_cleanup_push(end_teardown_cleanup, NULL);
    graph_context_prepare_destroy(ctx, id);
    res = driver_destroy(ctx);
    if (res == CUDA_SUCCESS) {
        graph_context_destroyed(ctx, id);
        module_context_destroyed(ctx, id);
        array_context_destroyed(ctx, id);
        chunk_context_destroyed(ctx, id);
        uncharge_created_context(ctx, id);
    }
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    return res;
}


CUresult cuCtxDestroy_v2(CUcontext ctx) {
    return destroy_context(
        ctx, (context_destroy_fn)CUDA_FIND_ENTRY(cuda_library_entry, cuCtxDestroy_v2));
}


CUresult cuCtxGetApiVersion ( CUcontext ctx, unsigned int* version ){
    LOG_INFO("into cuCtxGetApiVersion ctx=%p",ctx);
    CUresult res =  CUDA_OVERRIDE_CALL(cuda_library_entry,cuCtxGetApiVersion,ctx,version);
    if (res!=CUDA_SUCCESS){
        LOG_ERROR("cuCtxGetApiVersion res=%d",res);
    }
    return res;
}

CUresult cuCtxGetCacheConfig ( CUfunc_cache* pconfig ){
    LOG_DEBUG("into cuCtxGetCacheConfig");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuCtxGetCacheConfig,pconfig);
}

CUresult cuCtxGetCurrent ( CUcontext* pctx ){
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuCtxGetCurrent,pctx);
    return res;
}

CUresult cuCtxGetFlags ( unsigned int* flags ){
    LOG_DEBUG("into cuCtxGetFlags flags=%p",flags);
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuCtxGetFlags,flags);
}

CUresult cuCtxGetLimit ( size_t* pvalue, CUlimit limit ){
    LOG_DEBUG("into cuCtxGetLimit pvalue=%p",pvalue);
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuCtxGetLimit,pvalue,limit);
}

CUresult cuCtxGetSharedMemConfig ( CUsharedconfig* pConfig ){
    LOG_DEBUG("cuCtxGetSharedMemConfig pConfig=%p",pConfig);
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuCtxGetSharedMemConfig,pConfig);
}

CUresult cuCtxGetStreamPriorityRange ( int* leastPriority, int* greatestPriority ){
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuCtxGetStreamPriorityRange,leastPriority,greatestPriority);
    if (res!=CUDA_SUCCESS){
        LOG_ERROR("cuCtxGetStreamPriorityRange err=%d",res);
    }
    return res;
}

CUresult cuCtxPopCurrent_v2 ( CUcontext* pctx ){
    LOG_INFO("cuCtxPopCurrent pctx=%p",pctx);
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuCtxPopCurrent_v2,pctx);
}

CUresult cuCtxPushCurrent_v2 ( CUcontext ctx ){
    LOG_INFO("cuCtxPushCurrent ctx=%p",ctx);
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuCtxPushCurrent_v2,ctx);
}

CUresult cuCtxSetCacheConfig ( CUfunc_cache config ){
    LOG_DEBUG("cuCtxSetCacheConfig config=%d",config);
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuCtxSetCacheConfig,config);
}

CUresult cuCtxSetCurrent ( CUcontext ctx ){
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuCtxSetCurrent,ctx);
    if (res!=CUDA_SUCCESS){
        LOG_ERROR("cuCtxSetCurrent111 failed res=%d ctx=%p",res,ctx);
    }
    return res;
}

CUresult cuCtxSetSharedMemConfig ( CUsharedconfig config ){
    LOG_DEBUG("cuCtxSetSharedMemConfig");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuCtxSetSharedMemConfig,config);
}

/* Retire only submissions covered by the snapshot for the synchronized
 * context. The legacy API and a NULL v2 argument select the current one. */
static CUresult synchronize_context(CUcontext ctx, int explicit_api) {
    uint64_t submitted = graph_sync_begin();
    CUresult res = explicit_api
        ? CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxSynchronize_v2, ctx)
        : CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxSynchronize);
    if (res != CUDA_SUCCESS) return res;
    if (ctx == NULL &&
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetCurrent, &ctx) != CUDA_SUCCESS)
        return res;
    memory_op_enter();
    graph_synchronized(ctx, NULL, 1, submitted);
    async_pool_limit_synced();
    memory_op_leave();
    return res;
}

CUresult cuCtxSynchronize(void) {
    return synchronize_context(NULL, 0);
}

CUresult cuCtxSynchronize_v2(CUcontext ctx) {
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuCtxSynchronize_v2) == NULL)
        return CUDA_ERROR_NOT_SUPPORTED;
    return synchronize_context(ctx, 1);
}

/** Attach to the current context, counting the reference a later cuCtxDetach drops. */
CUresult cuCtxAttach(CUcontext *pctx, unsigned int flags) {
    LOG_DEBUG("into cuCtxAttach pctx=%p flags=%u", pctx, flags);
    CUresult res;
    pthread_mutex_lock(&created_context_ref_mutex);
    pthread_cleanup_push(unlock_legacy_context_cleanup, &created_context_ref_mutex);
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxAttach, pctx, flags);
    if (res == CUDA_SUCCESS && pctx != NULL) {
        created_context_add_ref(*pctx, graph_context_id(*pctx), 1);
    }
    pthread_cleanup_pop(1);
    return res;
}

/** Detach from a context. Dropping the last reference destroys it like
 * cuCtxDestroy, so the same cleanup runs and its charge is refunded. */
CUresult cuCtxDetach(CUcontext ctx) {
    CUresult res;
    int loads_locked = lock_module_loads();
    pthread_cleanup_push(unlock_module_loads_cleanup, &loads_locked);
    pthread_mutex_t *legacy = legacy_context_lock();
    pthread_cleanup_push(unlock_legacy_context_cleanup, legacy);
    cuuint64_t id = graph_context_id(ctx);
    LOG_DEBUG("into cuCtxDetach ctx=%p", ctx);
    memory_op_enter();
    pthread_cleanup_push(leave_ctx_memory_op_cleanup, NULL);
    pthread_mutex_lock(&created_context_ref_mutex);
    pthread_cleanup_push(unlock_legacy_context_cleanup, &created_context_ref_mutex);
    int last = created_context_refs(ctx, id) == 1;
    if (last) graph_context_prepare_destroy(ctx, id);
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxDetach, ctx);
    if (res == CUDA_SUCCESS) {
        if (last) {
            graph_context_destroyed(ctx, id);
            module_context_destroyed(ctx, id);
            array_context_destroyed(ctx, id);
            chunk_context_destroyed(ctx, id);
            uncharge_created_context(ctx, id);
        } else {
            created_context_add_ref(ctx, id, -1);
        }
    }
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    pthread_cleanup_pop(1);
    return res;
}

/* The driver still exports the names cuda.h maps to _v2 today. A program that
 * looks them up by name frees the same memory, so they run the same cleanup.
 * They keep the driver's old entry points, which are stricter: the old
 * cuCtxDestroy refuses a context that is not current to the caller. */
#undef cuDevicePrimaryCtxRelease
CUresult cuDevicePrimaryCtxRelease(CUdevice dev) {
    void *driver = CUDA_FIND_ENTRY(cuda_library_entry, cuDevicePrimaryCtxRelease);
    if (driver == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    return release_primary_context(dev, (primary_teardown_fn)driver);
}

#undef cuDevicePrimaryCtxReset
CUresult cuDevicePrimaryCtxReset(CUdevice dev) {
    void *driver = CUDA_FIND_ENTRY(cuda_library_entry, cuDevicePrimaryCtxReset);
    if (driver == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    return reset_primary_context(dev, (primary_teardown_fn)driver);
}

#undef cuCtxDestroy
CUresult cuCtxDestroy(CUcontext ctx) {
    void *driver = CUDA_FIND_ENTRY(cuda_library_entry, cuCtxDestroy);
    if (driver == NULL) return CUDA_ERROR_NOT_SUPPORTED;
    return destroy_context(ctx, (context_destroy_fn)driver);
}
