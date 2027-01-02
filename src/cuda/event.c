#include <pthread.h>
#include <inttypes.h>
#include <limits.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>

#include "allocator/allocator.h"
#include "include/libcuda_hook.h"
#include "include/libvgpu.h"
#include "include/memory_limit.h"
#include "include/utils.h"

typedef struct {
    CUcontext ctx;
    cuuint64_t ctx_id;
    CUdevice dev;
    int64_t before;
    int sampled;
    int locked;
    int graph_quiesced;
    int load_open;  /* pool calls in other threads may run during the load */
    int outside_pools;  /* before leaves pool memory out */
    /* before + pools_offset is the baseline with pool memory in. */
    int64_t pools_offset;
    /* Set for a kernel's first use: begin_module_load checks it again under
     * the lock and skips sampling if another thread already used it here. */
    const void *kernel;
    const void *library;
    int kernel_used;
    /* The launch context was pushed for the accounting and must be popped. */
    int ctx_pushed;
    /* Reserved before a first use, so its resident charge always has a
     * record to be refunded from. */
    void *record;
    /* For a first launch: heap growth charged when the context's heap limit
     * was set, which the driver had not backed before this launch. */
    size_t heap_unbacked;
    uint64_t teardown_snapshot;
} module_load_scope_t;

/* The scope of a graph build or destroy (graph_memory_begin). */
static __thread module_load_scope_t graph_scope;

static void module_load_scope_cleanup(void *arg) {
    module_load_scope_t *scope = (module_load_scope_t *)arg;
    if (scope->graph_quiesced) {
        module_graph_quiesce_leave();
        scope->graph_quiesced = 0;
    }
    if (scope->load_open) {
        module_graph_load_open(0);
        scope->load_open = 0;
    }
    if (scope->locked) {
        module_graph_build(0);
        module_load_unlock();
        scope->locked = 0;
    }
    if (scope->ctx_pushed) {
        CUcontext popped;
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxPopCurrent_v2, &popped);
        scope->ctx_pushed = 0;
    }
    module_record_discard(scope->record);
    scope->record = NULL;
}

static void unlock_module_load_cleanup(void *unused) {
    (void)unused;
    module_load_unlock();
}

static void leave_memory_sampling_cleanup(void *unused) {
    (void)unused;
    memory_sampling_leave();
}

/* Samples memory the process holds but HAMi-core has not charged. With
 * teardown_gen it also reads the teardown generation, inside the sampling
 * window: a context teardown runs as a memory op, so none is half done there
 * and two equal readings mean no teardown ran between the samples. */
static int sample_unaccounted_self_bytes(CUdevice dev, int64_t *out,
                                         uint64_t *teardown_gen) {
    int32_t hostpid = 0;
    uint64_t tracked = 0;
    uint64_t nvml_used = 0;
    int ret = -1;
    memory_sampling_enter();
    pthread_cleanup_push(leave_memory_sampling_cleanup, NULL);
    if (get_self_device_memory_snapshot(dev, &hostpid, &tracked) == 0 &&
        get_process_gpu_memory(hostpid, dev, &nvml_used) == 0) {
        *out = (int64_t)nvml_used - (int64_t)tracked;
        if (teardown_gen != NULL) {
            *teardown_gen = module_teardown_snapshot();
        }
        ret = 0;
    }
    pthread_cleanup_pop(1);
    return ret;
}

#define SAMPLE_NO_POOLS (-2)

/* A sample without pool memory, so pool calls in other threads during a load
 * do not change it. Taken again if the pools moved or could not be read. */
static int sample_outside_pools(CUdevice dev, int64_t *out, int64_t *offset,
                                uint64_t *teardown_gen) {
    for (int i = 0; i < 3; i++) {
        int64_t held, owed, held_after, owed_after, raw;
        if (pool_memory_snapshot(dev, &held, &owed) != 0) {
            continue;
        }
        *offset = held - owed;
        if (sample_unaccounted_self_bytes(dev, &raw, teardown_gen) != 0) {
            return -1;
        }
        if (pool_memory_snapshot(dev, &held_after, &owed_after) != 0) {
            continue;
        }
        if (held == held_after && owed == owed_after) {
            *out = raw - held + owed;
            return 0;
        }
    }
    return SAMPLE_NO_POOLS;
}

/* A limit change retries a failed sample, so one dropped reading does not
 * leave the change unmeasured. */
#define LIMIT_SAMPLE_ATTEMPTS 3

static int sample_with_retry(CUdevice dev, int attempts, int64_t *out,
                             uint64_t *teardown_gen) {
    for (int i = 0; i < attempts; i++) {
        if (i > 0) {
            usleep(1000);
        }
        if (sample_unaccounted_self_bytes(dev, out, teardown_gen) == 0) {
            return 0;
        }
    }
    return -1;
}

static void begin_module_load(module_load_scope_t *scope, int attempts, int open_load) {
    /* module_load_lock protects the warning state across all cuModuleLoad* calls. */
    static int pre_load_failed[CUDA_DEVICE_MAX_COUNT];

    const void *kernel = scope->kernel;
    int ctx_pushed = scope->ctx_pushed;
    void *record = scope->record;
    memset(scope, 0, sizeof(*scope));
    scope->kernel = kernel;
    scope->ctx_pushed = ctx_pushed;
    scope->record = record;
    scope->dev = -1;
    ENSURE_RUNNING();
    module_load_lock();
    scope->locked = 1;
    module_graph_build(scope == &graph_scope);
    module_graph_quiesce_enter();
    scope->graph_quiesced = 1;
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuCtxGetCurrent) != NULL &&
        CUDA_FIND_ENTRY(cuda_library_entry, cuCtxGetDevice) != NULL &&
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetCurrent, &scope->ctx) == CUDA_SUCCESS &&
        scope->ctx != NULL &&
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetDevice, &scope->dev) == CUDA_SUCCESS) {
        if (scope->kernel != NULL &&
            !module_kernel_unused(scope->kernel, scope->ctx, &scope->library)) {
            scope->kernel_used = 1;
            return;
        }
        scope->ctx_id = graph_context_id(scope->ctx);
        int rc = open_load ? sample_outside_pools(scope->dev, &scope->before, &scope->pools_offset,
                                                  &scope->teardown_snapshot)
                           : SAMPLE_NO_POOLS;
        open_load = rc == 0;
        if (rc == SAMPLE_NO_POOLS) {
            scope->pools_offset = 0;
            rc = sample_with_retry(scope->dev, attempts, &scope->before, &scope->teardown_snapshot);
            /* This sample counts pool memory, which a launch may place. */
            if (scope == &graph_scope && module_graph_build(1)) rc = -1;
        }
        scope->sampled = rc == 0;
        if (scope->sampled) {
            /* An earlier placement on this device whose own sample failed is
             * charged first, and its bytes leave this baseline. */
            scope->before -= (int64_t)module_pending_resolve(scope->dev, scope->before + scope->pools_offset);
            if (scope->kernel != NULL &&
                !module_kernel_unused(scope->kernel, scope->ctx, &scope->library)) {
                scope->kernel_used = 1;
                return;
            }
        }
        int valid_dev = scope->dev >= 0 && scope->dev < CUDA_DEVICE_MAX_COUNT;
        if (!scope->sampled && (!valid_dev || !pre_load_failed[scope->dev])) {
            LOG_WARN("failed to sample pre-load GPU memory on dev=%d, skipping module accounting", scope->dev);
        }
        if (valid_dev) {
            pre_load_failed[scope->dev] = !scope->sampled;
        }
    }
    if (open_load && scope->sampled) {
        module_graph_load_open(1);
        scope->load_open = scope->outside_pools = 1;
        module_graph_quiesce_leave();
        scope->graph_quiesced = 0;
    }
}

/* The driver refuses any change of the malloc heap once a kernel has used
 * it, even to the size it has (an RTX 4050 returns CUDA_ERROR_INVALID_VALUE
 * from the launch on, before any synchronization), so setting it to that
 * size tells whether the current context's heap is backed: 1 if it is, 0 if
 * not, -1 if that cannot be told. */
static int malloc_heap_backed(void) {
    size_t now = 0;
    if (CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetLimit, &now,
                           CU_LIMIT_MALLOC_HEAP_SIZE) != CUDA_SUCCESS) {
        return -1;
    }
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxSetLimit,
                                      CU_LIMIT_MALLOC_HEAP_SIZE, now);
    return res == CUDA_SUCCESS ? 0 : res == CUDA_ERROR_INVALID_VALUE ? 1 : -1;
}

/* Heap growth already charged that this first use backed, if it did: taken
 * from the context's record, to be left out of what the use is charged.
 * When it cannot be told whether the use backed the heap, nothing is taken
 * out: a later read cannot tell which launch backed it either, so the use
 * keeps its full charge and the heap keeps its own. */
static size_t heap_backed_by_use(module_load_scope_t *scope) {
    if (scope->heap_unbacked == 0 || malloc_heap_backed() != 1) {
        return 0;
    }
    module_heap_unbacked_set(scope->ctx, scope->ctx_id, scope->dev, 0);
    return scope->heap_unbacked;
}

/* A heap change whose new limit could not be read keeps its charge (see
 * limit_change_backed_later). Before a first use is sampled, the limit is
 * read again and that charge settled, so the use is measured against what
 * the heap was really charged for. While it still cannot be read, the
 * charge stays as it was. */
static void heap_settle_unread_limit(module_load_scope_t *scope) {
    size_t charged_for = 0;
    size_t now = 0;
    if (!module_heap_charged_limit(scope->ctx, scope->ctx_id, scope->dev, &charged_for) ||
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetLimit, &now,
                           CU_LIMIT_MALLOC_HEAP_SIZE) != CUDA_SUCCESS) {
        return;
    }
    allocator_no_cancel_enter();
    size_t paid = module_heap_unbacked(scope->ctx, scope->ctx_id, scope->dev);
    int64_t change = (int64_t)now - (int64_t)charged_for;
    /* As for a decrease that is read: at most what the heap was charged. */
    if (change < 0 && (uint64_t)(-change) > paid) {
        change = -(int64_t)paid;
    }
    if (change != 0) {
        /* The driver already accepted this limit, so a rounding the raise
         * was not charged for is charged even over quota. */
        module_adjust_heap_reserve(scope->ctx, scope->ctx_id, scope->dev, change, 1);
        module_heap_unbacked_set(scope->ctx, scope->ctx_id, scope->dev,
                                 (size_t)((int64_t)paid + change));
        /* Settled after the baseline, as a pending charge is in
         * begin_module_load, so the baseline moves with it. */
        scope->before -= change;
    }
    module_heap_charged_limit_set(scope->ctx, scope->ctx_id, scope->dev, 0, 0);
    allocator_no_cancel_leave();
}

/* The sample that closes begin_module_load's, and once more after a refused
 * graph is destroyed. */
static int sample_after_load(module_load_scope_t *scope, int64_t *after) {
    int rc = SAMPLE_NO_POOLS;
    if (scope->outside_pools) {
        int64_t offset;
        if (!scope->graph_quiesced) module_graph_quiesce_enter();
        scope->graph_quiesced = 1;
        rc = sample_outside_pools(scope->dev, after, &offset, NULL);
        if (scope->load_open) module_graph_load_open(0);
        scope->load_open = 0;
        if (rc != SAMPLE_NO_POOLS) {
            /* Charged later from the pools as they are now. */
            scope->pools_offset = offset;
        }
    }
    if (rc == SAMPLE_NO_POOLS) {
        rc = sample_unaccounted_self_bytes(scope->dev, after, NULL);
        scope->before += scope->pools_offset;
        scope->pools_offset = scope->outside_pools = 0;
        if (scope == &graph_scope && module_graph_build(1)) {
            LOG_WARN("a launch ran beside a graph call on dev=%d, skipping its accounting", scope->dev);
            *after = scope->before;
            rc = 0;
        }
    }
    return rc;
}

/* Samples after the native call and charges what it placed to handle.  A load
 * that would pass the limit is undone with rollback.  With rollback NULL the
 * memory is already in use and cannot be undone, so it is charged anyway and
 * the limit refuses the next allocation instead. */
static CUresult finish_code_load(module_load_scope_t *scope, void *handle, CUresult res,
                                 CUresult (*rollback)(void *)) {
    if (res != CUDA_SUCCESS || handle == NULL || !scope->sampled) {
        if (res == CUDA_SUCCESS && scope->kernel != NULL && scope->ctx != NULL) {
            /* No baseline was taken before this use, and any later one
             * already includes what it placed, so retrying would cost a
             * sample per launch and still measure nothing. */
            module_kernel_mark_used(scope->kernel, scope->ctx);
        }
        module_load_scope_cleanup(scope);
        return res;
    }
    /* Keep post-load sampling and admission/rollback atomic under cancel so a
     * loaded module cannot remain resident without a quota charge. */
    allocator_no_cancel_enter();
    /* The heap this use backed was charged when its limit was set. Asked
     * before the sample, so a heap found backed is in it: a launch outside
     * the load lock that backs the heap after the sample would otherwise
     * have its heap taken out of code this use placed. */
    size_t heap = heap_backed_by_use(scope);
    int64_t after = 0;
    size_t size = 0;
    int measured = sample_after_load(scope, &after) == 0;
    if (measured) {
        if (after > scope->before) {
            size = (size_t)(after - scope->before);
        }
    } else {
        LOG_WARN("failed to sample post-load GPU memory on dev=%d", scope->dev);
    }
    if (measured) {
        size = size > heap ? size - heap : 0;
    }
    if (!measured) {
        /* The next sample on this device charges it from this baseline. */
        void *record = scope->record != NULL ? scope->record : module_record_reserve();
        scope->record = NULL;
        module_pending_set(scope->dev, (CUmodule)handle, scope->kernel, scope->ctx,
                           scope->ctx_id, 0, scope->before + scope->pools_offset + (int64_t)heap, record);
    }
    if (scope->kernel != NULL) {
        /* Marked under the load lock, so no other thread samples it too. */
        if (measured) {
            module_kernel_mark_used(scope->kernel, scope->ctx);
        } else {
            module_kernel_mark_pending(scope->kernel, scope->ctx);
        }
    }
    if (scope->graph_quiesced) {
        module_graph_quiesce_leave();
        scope->graph_quiesced = 0;
    }
    if (size > 0 && rollback == NULL) {
        module_charge_resident((CUmodule)handle, scope->ctx, scope->ctx_id, scope->dev, size,
                               scope->record);
        scope->record = NULL;
    } else if (size > 0) {
        CUresult admit_res = module_admit_loaded((CUmodule)handle, scope->ctx, scope->ctx_id,
                                                 scope->dev, size);
        if (admit_res != CUDA_SUCCESS) {
            CUresult unload_res = rollback(handle);
            void *record = unload_res == CUDA_SUCCESS ? NULL : module_record_reserve();
            if (record == NULL) {
                if (unload_res != CUDA_SUCCESS) {
                    LOG_WARN("failed to roll back rejected module load: %d", unload_res);
                }
                module_load_scope_cleanup(scope);
                allocator_no_cancel_leave();
                return admit_res;
            }
            /* It stays resident, so keep it: the caller can still unload it,
             * and the charge past the limit refuses the next allocation. */
            LOG_WARN("failed to roll back rejected module load: %d, keeping it charged",
                     unload_res);
            module_charge_resident((CUmodule)handle, scope->ctx, scope->ctx_id, scope->dev,
                                   size, record);
        }
    }
    module_load_scope_cleanup(scope);
    allocator_no_cancel_leave();
    return CUDA_SUCCESS;
}

/* An executable graph holds memory that no allocation reports, 336 MiB for
 * 50,000 nodes on a T4, and that driver keeps it after the destroy for the
 * next graph. So the context is charged for what an instantiate adds and gets
 * back only what a destroy frees; its teardown drops the rest. */
void graph_memory_begin(void) {
    /* A cancel waits until the call is over, so the load lock is released. */
    allocator_no_cancel_enter();
    begin_module_load(&graph_scope, 1, 1);
}

/* exec is the graph an instantiate made, NULL for a destroy. A graph past the
 * limit is destroyed, what the driver keeps of it stays charged, and 1 is
 * returned. */
int graph_memory_end(CUresult res, CUgraphExec exec) {
    module_load_scope_t *scope = &graph_scope;
    int refused = 0;
    int64_t now = 0;
    if (res == CUDA_SUCCESS && scope->sampled) {
        if (module_prepare_limit_entry(scope->ctx, scope->ctx_id, scope->dev) != 0 ||
            sample_after_load(scope, &now) != 0) {
            LOG_WARN("failed to sample post-graph GPU memory on dev=%d", scope->dev);
            now = scope->before;
            /* As for a module, the next sample on this device charges it. */
            if (exec != NULL) {
                module_pending_set(scope->dev, NULL, NULL, scope->ctx, scope->ctx_id, 0,
                                   now + scope->pools_offset, NULL);
            }
        }
        if (exec != NULL && now > scope->before) {
            module_adjust_graph_reserve(scope->ctx, scope->ctx_id, scope->dev, now - scope->before);
            now = scope->before;
            if (oom_check(scope->dev, 0)) {
                refused = 1;
                CUDA_OVERRIDE_CALL(cuda_library_entry, cuGraphExecDestroy, exec);
                graph_exec_destroyed(exec);
                exec = NULL;
                if (sample_after_load(scope, &now) != 0) now = scope->before;
            }
        }
        if (exec == NULL && now < scope->before) {
            module_adjust_graph_reserve(scope->ctx, scope->ctx_id, scope->dev, now - scope->before);
        }
    }
    module_load_scope_cleanup(scope);
    allocator_no_cancel_leave();
    return refused;
}

static CUresult unload_module_native(void *handle) {
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuModuleUnload) == NULL) {
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuModuleUnload, (CUmodule)handle);
}

static CUresult finish_module_load(module_load_scope_t *scope,
                                   CUmodule *module, CUresult res) {
    void *handle = (res == CUDA_SUCCESS && module != NULL) ? (void *)*module : NULL;
    CUresult out = finish_code_load(scope, handle, res, unload_module_native);
    if (res == CUDA_SUCCESS && out != CUDA_SUCCESS && module != NULL) {
        *module = NULL;
    }
    return out;
}

/* Put the previous limit back. Returns 1 when the driver accepted it. */
static int restore_limit(CUlimit limit, int have_old, size_t old_value) {
    if (!have_old) {
        return 0;
    }
    CUresult undo_res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxSetLimit,
                                           limit, old_value);
    if (undo_res != CUDA_SUCCESS) {
        LOG_WARN("failed to restore limit %d: %d", (int)limit, undo_res);
        return 0;
    }
    return 1;
}

/* Limits the driver backs with device memory. The others (L2 cache, shared
 * memory, ...) hold none and are passed straight through. */
static int limit_reserves_memory(CUlimit limit) {
    switch (limit) {
    case CU_LIMIT_STACK_SIZE:
    case CU_LIMIT_PRINTF_FIFO_SIZE:
    case CU_LIMIT_MALLOC_HEAP_SIZE:
    case CU_LIMIT_DEV_RUNTIME_SYNC_DEPTH:
    case CU_LIMIT_DEV_RUNTIME_PENDING_LAUNCH_COUNT:
        return 1;
    default:
        return 0;
    }
}

/* The change of a limit the driver backs later, not when it is set: the
 * device malloc heap gets its memory when the first kernel that calls malloc
 * is launched (1 GiB set, 0 MiB at cuCtxSetLimit, 1026 MiB at that launch on
 * an RTX 4050), so a sample here sees none of it. Returns the change, as the
 * driver reports the new limit, or 0 for other limits, and sets *charged_for
 * to the limit the charge is then made for (-1 for other limits).
 *
 * The driver may round the limit up, so a new limit that cannot be read is
 * not taken from the request: a decrease keeps its charge, and a raise is
 * charged as asked. Either way the limit the charge was made for is kept,
 * and the next change is measured from it, so what was kept or missed is
 * settled then and never charged or refunded twice. */
static int64_t limit_change_backed_later(module_load_scope_t *scope, CUlimit limit,
                                         int have_old, size_t old_value, size_t value,
                                         int *unread, size_t *charged_for) {
    size_t now = 0;
    size_t from = old_value;
    *unread = -1;
    if (limit != CU_LIMIT_MALLOC_HEAP_SIZE || !have_old) {
        return 0;
    }
    module_heap_charged_limit(scope->ctx, scope->ctx_id, scope->dev, &from);
    if (CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetLimit, &now, limit) != CUDA_SUCCESS) {
        *unread = 1;
        *charged_for = value > from ? value : from;
        return (int64_t)*charged_for - (int64_t)from;
    }
    *unread = 0;
    *charged_for = now;
    return (int64_t)now - (int64_t)from;
}

/* A change that cannot be measured after retries, or whose samples a context
 * teardown may have changed, stays as the driver made it and is not charged.
 * The context keeps what earlier changes were charged: that memory may still
 * be resident, and the charge is refunded when the context is destroyed.
 * Accounting fails
 * the call only when a measured raise does not fit the quota and the old limit
 * can be put back; if it cannot, the raise stays and is charged even over
 * quota. A caller that knows what the change costs passes it as estimate,
 * which is charged (or refunded, when negative) in place of a measurement
 * that fails. */
static CUresult finish_limit_change(module_load_scope_t *scope, CUlimit limit,
                                    int have_old, size_t old_value, size_t value,
                                    CUresult res, int64_t estimate, int64_t *charged) {
    *charged = 0;
    if (res != CUDA_SUCCESS) {
        module_load_scope_cleanup(scope);
        return res;
    }
    allocator_no_cancel_enter();
    int64_t after = 0;
    uint64_t teardown_after = 0;
    int measured = scope->sampled &&
                   sample_with_retry(scope->dev, LIMIT_SAMPLE_ATTEMPTS, &after,
                                     &teardown_after) == 0 &&
                   teardown_after == scope->teardown_snapshot;
    if (scope->graph_quiesced) {
        module_graph_quiesce_leave();
        scope->graph_quiesced = 0;
    }
    int64_t delta = measured ? after - scope->before : 0;
    /* A heap raise is charged when it is set, as the program asked for it,
     * and refunded when it is lowered before the heap is used. */
    int heap_unread = -1;
    size_t heap_charged_for = 0;
    int64_t later = scope->ctx != NULL && scope->dev >= 0
                        ? limit_change_backed_later(scope, limit, have_old, old_value, value,
                                                    &heap_unread, &heap_charged_for)
                        : 0;
    int heap_change = 0;
    size_t heap_paid = 0;
    if ((later > 0 && later > delta) || (later < 0 && later < delta)) {
        heap_paid = module_heap_unbacked(scope->ctx, scope->ctx_id, scope->dev);
        /* A decrease refunds at most what raising the heap was charged. */
        if (later < 0 && (uint64_t)(-later) > heap_paid) {
            later = -(int64_t)heap_paid;
        }
        delta = later;
        measured = 1;
        heap_change = 1;
    }
    if (!measured && scope->ctx != NULL && scope->dev >= 0) {
        if (estimate != 0) {
            LOG_WARN("could not measure limit %d on dev=%d; charging an estimated %" PRId64
                     " bytes", (int)limit, scope->dev, estimate);
            delta = estimate;
        } else {
            LOG_WARN("could not measure limit %d on dev=%d; the change is not charged",
                     (int)limit, scope->dev);
        }
    }
    {
        if (delta != 0) {
            CUresult admit_res = heap_change
                                     ? module_adjust_heap_reserve(scope->ctx, scope->ctx_id,
                                                                  scope->dev, delta, 0)
                                     : module_adjust_limit_reserve(scope->ctx, scope->ctx_id,
                                                                   scope->dev, delta, 0);
            if (admit_res == CUDA_SUCCESS) {
                *charged = delta;
                if (heap_change) {
                    module_heap_unbacked_set(scope->ctx, scope->ctx_id, scope->dev,
                                             (size_t)((int64_t)heap_paid + delta));
                }
            } else {
                if (restore_limit(limit, have_old, old_value)) {
                    res = admit_res;
                    /* Counted only here: when the old limit cannot be
                     * restored, the raise is charged and the call succeeds. */
                    count_memory_refusal(scope->dev);
                } else {
                    LOG_WARN("limit %d stays raised; charging it over quota", (int)limit);
                    if (heap_change) {
                        module_adjust_heap_reserve(scope->ctx, scope->ctx_id,
                                                   scope->dev, delta, 1);
                    } else {
                        module_adjust_limit_reserve(scope->ctx, scope->ctx_id,
                                                    scope->dev, delta, 1);
                    }
                    *charged = delta;
                    if (heap_change) {
                        module_heap_unbacked_set(scope->ctx, scope->ctx_id, scope->dev,
                                                 (size_t)((int64_t)heap_paid + delta));
                    }
                }
            }
        }
    }
    /* A heap change that stands records whether the next one is measured
     * from the limit read now or from the one this charge was made for. */
    if (heap_unread >= 0 && res == CUDA_SUCCESS) {
        module_heap_charged_limit_set(scope->ctx, scope->ctx_id, scope->dev, heap_unread,
                                      heap_charged_for);
    }
    module_load_scope_cleanup(scope);
    allocator_no_cancel_leave();
    return res;
}

/* Bumped by every stack limit change, so launch_reserve_local_memory checks
 * the limit again after a program lowers it. */
static _Atomic uint64_t stack_limit_gen = 1;

static CUresult set_limit_accounted(CUlimit limit, size_t value, int64_t estimate,
                                    int64_t *charged);
static void stack_pending_clear(CUcontext ctx, cuuint64_t ctx_id);

/* A context limit can hold device memory as soon as it is set: raising
 * CU_LIMIT_STACK_SIZE backs the new stack for every resident thread. Sample
 * the change like a module load and charge it to the context; when the charge
 * does not fit, restore the previous limit and report out of memory. */
CUresult cuCtxSetLimit(CUlimit limit, size_t value) {
    LOG_DEBUG("cuCtxSetLimit limit=%d value=%zu", (int)limit, value);
    int64_t charged;
    return set_limit_accounted(limit, value, 0, &charged);
}

static CUresult set_limit_accounted(CUlimit limit, size_t value, int64_t estimate,
                                    int64_t *charged) {
    *charged = 0;
    if (!limit_reserves_memory(limit)) {
        return CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxSetLimit, limit, value);
    }
    size_t old_value = 0;
    int have_old;
    module_load_scope_t scope = {0};
    CUresult res;
    pthread_cleanup_push(module_load_scope_cleanup, &scope);
    begin_module_load(&scope, LIMIT_SAMPLE_ATTEMPTS, 0);
    /* Read the old limit under the lock, so a rollback restores the limit
     * another thread may have just set instead of an older one. */
    CUresult old_res = CUDA_FIND_ENTRY(cuda_library_entry, cuCtxGetLimit) == NULL
        ? CUDA_ERROR_NOT_SUPPORTED
        : CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetLimit, &old_value, limit);
    have_old = old_res == CUDA_SUCCESS;
    if (limit == CU_LIMIT_MALLOC_HEAP_SIZE && !have_old) {
        /* No sample sees a heap change, so without the old size a raise
         * could be neither charged nor put back. */
        LOG_WARN("could not read the malloc heap limit: %d; leaving it unchanged", old_res);
        res = old_res;
    } else if (scope.ctx != NULL && scope.dev >= 0 &&
        module_prepare_limit_entry(scope.ctx, scope.ctx_id, scope.dev) != 0) {
        /* Without an entry a charge would have no owner to refund it. */
        LOG_WARN("no memory to track limit %d on dev=%d; leaving it unchanged",
                 (int)limit, scope.dev);
        res = CUDA_ERROR_OUT_OF_MEMORY;
    } else {
        res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxSetLimit, limit, value);
        if (res == CUDA_SUCCESS && limit == CU_LIMIT_STACK_SIZE && scope.ctx != NULL) {
            /* The limit now says what the stack is: growth charged ahead of
             * a launch no longer applies. */
            stack_pending_clear(scope.ctx, scope.ctx_id);
        }
        res = finish_limit_change(&scope, limit, have_old, old_value, value, res, estimate, charged);
    }
    pthread_cleanup_pop(1);
    if (limit == CU_LIMIT_STACK_SIZE) {
        atomic_fetch_add(&stack_limit_gen, 1);
    }
    return res;
}

CUresult cuEventCreate ( CUevent* phEvent, unsigned int  Flags ){
    LOG_DEBUG("cuEventCreate Event=%p",phEvent);
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuEventCreate,phEvent,Flags);
}

CUresult cuEventDestroy_v2 ( CUevent hEvent ){
    LOG_DEBUG("cuEventDestroy_v2 hEvent=%p",hEvent);
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuEventDestroy_v2,hEvent);
}

CUresult cuModuleLoad(CUmodule *module, const char *fname) {
    LOG_DEBUG("cuModuleLoad fname=%s", fname != NULL ? fname : "(null)");
    module_load_scope_t scope = {0};
    CUresult res;
    pthread_cleanup_push(module_load_scope_cleanup, &scope);
    begin_module_load(&scope, 1, 1);
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuModuleLoad, module, fname);
    res = finish_module_load(&scope, module, res);
    pthread_cleanup_pop(1);
    return res;
}

CUresult cuModuleLoadData(CUmodule *module, const void *image) {
    LOG_DEBUG("cuModuleLoadData module=%p", module);
    module_load_scope_t scope = {0};
    CUresult res;
    pthread_cleanup_push(module_load_scope_cleanup, &scope);
    begin_module_load(&scope, 1, 1);
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuModuleLoadData, module, image);
    res = finish_module_load(&scope, module, res);
    pthread_cleanup_pop(1);
    return res;
}

CUresult cuModuleLoadDataEx(CUmodule *module, const void *image, unsigned int numOptions,
                            CUjit_option *options, void **optionValues) {
    LOG_DEBUG("cuModuleLoadDataEx module=%p", module);
    module_load_scope_t scope = {0};
    CUresult res;
    pthread_cleanup_push(module_load_scope_cleanup, &scope);
    begin_module_load(&scope, 1, 1);
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuModuleLoadDataEx, module, image,
                             numOptions, options, optionValues);
    res = finish_module_load(&scope, module, res);
    pthread_cleanup_pop(1);
    return res;
}

CUresult cuModuleLoadFatBinary(CUmodule *module, const void *fatCubin) {
    LOG_DEBUG("cuModuleLoadFatBinary module=%p", module);
    module_load_scope_t scope = {0};
    CUresult res;
    pthread_cleanup_push(module_load_scope_cleanup, &scope);
    begin_module_load(&scope, 1, 1);
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuModuleLoadFatBinary, module, fatCubin);
    res = finish_module_load(&scope, module, res);
    pthread_cleanup_pop(1);
    return res;
}

CUresult cuModuleGetFunction ( CUfunction* hfunc, CUmodule hmod, const char* name ){
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuModuleGetFunction,hfunc,hmod,name);
    return res;
}

CUresult cuModuleUnload(CUmodule hmod) {
    LOG_DEBUG("cuModuleUnload");
    CUresult res;
    module_load_lock();
    pthread_cleanup_push(unlock_module_load_cleanup, NULL);
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuModuleUnload, hmod);
    if (res == CUDA_SUCCESS && hmod != NULL) {
        /* Also forgets the global lookups tracked under hmod. */
        module_library_unloaded(hmod);
    }
    pthread_cleanup_pop(1);
    return res;
}

/* Arguments of a global lookup, cuLibraryGetGlobal or cuModuleGetGlobal_v2. */
typedef struct {
    CUdeviceptr *dptr;
    size_t *bytes;
    void *handle;
    const char *name;
} get_global_args_t;

static int current_context(CUcontext *ctx) {
    *ctx = NULL;
    return CUDA_FIND_ENTRY(cuda_library_entry, cuCtxGetCurrent) != NULL &&
           CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetCurrent, ctx) == CUDA_SUCCESS &&
           *ctx != NULL;
}

/* With eager loading a module or library is placed in every context at
 * once; with lazy loading only where a kernel or global of it is first used.
 * The query exists from CUDA 11.7; older drivers load eagerly. */
int module_eager_loading(void) {
#if CUDA_VERSION >= 11070
    CUmoduleLoadingMode mode;
    return CUDA_FIND_ENTRY(cuda_library_entry, cuModuleGetLoadingMode) != NULL &&
           CUDA_OVERRIDE_CALL(cuda_library_entry, cuModuleGetLoadingMode, &mode) ==
               CUDA_SUCCESS &&
           mode == CU_MODULE_EAGER_LOADING;
#else
    return 1;
#endif
}

#if CUDA_VERSION >= 12000
/* CUDA 12+ runtimes load a program's kernels through the library API.  With
 * eager loading the code and globals are placed in the current context here;
 * with lazy loading (the default since 12.2) nothing is placed until a kernel
 * is first used, which module_kernel_first_use below accounts. */
static CUresult unload_library_native(void *handle) {
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuLibraryUnload) == NULL) {
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuLibraryUnload, (CUlibrary)handle);
}

/* An eager load is placed in every live context on every device, so each
 * device with one is sampled and charged; the charge on a device is split
 * among its contexts by module_admit_library_load. */
typedef struct {
    module_load_scope_t lock;  /* only its lock and quiesce state are used */
    module_live_ctx_t ctx[CUDA_DEVICE_MAX_COUNT];
    int64_t before[CUDA_DEVICE_MAX_COUNT];
    int sampled[CUDA_DEVICE_MAX_COUNT];
    size_t n;
} eager_load_t;

static CUresult finish_eager_load(eager_load_t *e, CUlibrary lib) {
    allocator_no_cancel_enter();
    size_t size[CUDA_DEVICE_MAX_COUNT] = {0};
    int measured[CUDA_DEVICE_MAX_COUNT] = {0};
    for (size_t i = 0; i < e->n; i++) {
        int64_t after = 0;
        if (!e->sampled[i]) {
            continue;
        }
        if (sample_unaccounted_self_bytes(e->ctx[i].dev, &after, NULL) != 0) {
            LOG_WARN("failed to sample post-load GPU memory on dev=%d", e->ctx[i].dev);
            continue;
        }
        measured[i] = 1;
        if (after > e->before[i]) {
            size[i] = (size_t)(after - e->before[i]);
        }
    }
    if (e->lock.graph_quiesced) {
        module_graph_quiesce_leave();
        e->lock.graph_quiesced = 0;
    }
    CUresult res = CUDA_SUCCESS;
    size_t i = 0;
    for (; i < e->n && res == CUDA_SUCCESS; i++) {
        if (size[i] > 0) {
            res = module_admit_library_load((CUmodule)lib, e->ctx[i].ctx, e->ctx[i].id,
                                            e->ctx[i].dev, size[i]);
        }
    }
    if (res != CUDA_SUCCESS) {
        CUresult unload_res = unload_library_native(lib);
        if (unload_res == CUDA_SUCCESS) {
            /* Gives back what other devices were already charged. */
            module_release_unloaded((CUmodule)lib);
        } else {
            /* It stays resident, so keep it: the caller can still unload
             * it, and the charge past the limit refuses the next
             * allocation.  i - 1 is the device that was refused. */
            LOG_WARN("failed to roll back rejected library load: %d, keeping it charged",
                     unload_res);
            for (size_t j = i - 1; j < e->n; j++) {
                if (size[j] > 0) {
                    module_charge_library_resident((CUmodule)lib, e->ctx[j].ctx, e->ctx[j].id,
                                                   e->ctx[j].dev, size[j]);
                }
            }
            res = CUDA_SUCCESS;
        }
    }
    if (res == CUDA_SUCCESS) {
        for (size_t j = 0; j < e->n; j++) {
            if (e->sampled[j] && !measured[j]) {
                /* The next sample on that device charges it. */
                module_pending_set(e->ctx[j].dev, (CUmodule)lib, NULL, e->ctx[j].ctx,
                                   e->ctx[j].id, 1, e->before[j], NULL);
            }
        }
    }
    module_load_scope_cleanup(&e->lock);
    allocator_no_cancel_leave();
    return res;
}

static CUresult load_library_eager(CUlibrary *library, CUresult (*call)(void *), void *arg,
                                   CUcontext cur) {
    eager_load_t e;
    CUresult res;
    memset(&e, 0, sizeof(e));
    CUdevice cur_dev = -1;
    if (cur != NULL && CUDA_FIND_ENTRY(cuda_library_entry, cuCtxGetDevice) != NULL &&
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetDevice, &cur_dev) == CUDA_SUCCESS) {
        e.ctx[0] = (module_live_ctx_t){cur_dev, cur, graph_context_id(cur)};
        e.n = 1;
    }
    e.n += module_live_contexts(cur_dev, e.ctx + e.n, CUDA_DEVICE_MAX_COUNT - e.n);
    if (e.n == 0) {
        /* No context yet. A runtime loads its library before it creates its
         * context, which places the library and is charged as context
         * memory; starting HAMi here would size the context without it. */
        return call(arg);
    }
    ENSURE_RUNNING();
    pthread_cleanup_push(module_load_scope_cleanup, &e.lock);
    module_load_lock();
    e.lock.locked = 1;
    module_graph_quiesce_enter();
    e.lock.graph_quiesced = 1;
    for (size_t i = 0; i < e.n; i++) {
        e.sampled[i] = sample_unaccounted_self_bytes(e.ctx[i].dev, &e.before[i], NULL) == 0;
        if (e.sampled[i]) {
            e.before[i] -= (int64_t)module_pending_resolve(e.ctx[i].dev, e.before[i]);
        } else {
            LOG_WARN("failed to sample pre-load GPU memory on dev=%d, skipping its library accounting",
                     e.ctx[i].dev);
        }
    }
    res = call(arg);
    if (res == CUDA_SUCCESS && library != NULL && *library != NULL) {
        res = finish_eager_load(&e, *library);
        if (res != CUDA_SUCCESS) {
            *library = NULL;
        }
    }
    pthread_cleanup_pop(1);
    return res;
}

static CUresult load_library(CUlibrary *library, CUresult (*call)(void *), void *arg) {
    CUcontext ctx;
    int has_ctx = current_context(&ctx);
    if (module_eager_loading()) {
        return load_library_eager(library, call, arg, has_ctx ? ctx : NULL);
    }
    if (!has_ctx) {
        /* A lazy load places nothing until a kernel is first used. */
        return call(arg);
    }
    module_load_scope_t scope = {0};
    CUresult res;
    pthread_cleanup_push(module_load_scope_cleanup, &scope);
    begin_module_load(&scope, 1, 1);
    res = call(arg);
    void *handle = (res == CUDA_SUCCESS && library != NULL) ? (void *)*library : NULL;
    CUresult out = finish_code_load(&scope, handle, res, unload_library_native);
    if (res == CUDA_SUCCESS && out != CUDA_SUCCESS && library != NULL) {
        *library = NULL;
    }
    res = out;
    pthread_cleanup_pop(1);
    return res;
}

typedef struct {
    CUlibrary *library;
    const void *code;
    const char *fileName;
    CUjit_option *jitOptions;
    void **jitOptionsValues;
    unsigned int numJitOptions;
    CUlibraryOption *libraryOptions;
    void **libraryOptionValues;
    unsigned int numLibraryOptions;
} library_load_args_t;

static CUresult library_load_data_native(void *arg) {
    library_load_args_t *a = (library_load_args_t *)arg;
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuLibraryLoadData, a->library, a->code,
                              a->jitOptions, a->jitOptionsValues, a->numJitOptions,
                              a->libraryOptions, a->libraryOptionValues, a->numLibraryOptions);
}

static CUresult library_load_file_native(void *arg) {
    library_load_args_t *a = (library_load_args_t *)arg;
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuLibraryLoadFromFile, a->library, a->fileName,
                              a->jitOptions, a->jitOptionsValues, a->numJitOptions,
                              a->libraryOptions, a->libraryOptionValues, a->numLibraryOptions);
}

CUresult cuLibraryLoadData(CUlibrary *library, const void *code, CUjit_option *jitOptions,
                           void **jitOptionsValues, unsigned int numJitOptions,
                           CUlibraryOption *libraryOptions, void **libraryOptionValues,
                           unsigned int numLibraryOptions) {
    LOG_DEBUG("cuLibraryLoadData library=%p", library);
    library_load_args_t args = {library, code, NULL, jitOptions, jitOptionsValues,
                                numJitOptions, libraryOptions, libraryOptionValues,
                                numLibraryOptions};
    return load_library(library, library_load_data_native, &args);
}

CUresult cuLibraryLoadFromFile(CUlibrary *library, const char *fileName, CUjit_option *jitOptions,
                               void **jitOptionsValues, unsigned int numJitOptions,
                               CUlibraryOption *libraryOptions, void **libraryOptionValues,
                               unsigned int numLibraryOptions) {
    LOG_DEBUG("cuLibraryLoadFromFile fileName=%s", fileName != NULL ? fileName : "(null)");
    library_load_args_t args = {library, NULL, fileName, jitOptions, jitOptionsValues,
                                numJitOptions, libraryOptions, libraryOptionValues,
                                numLibraryOptions};
    return load_library(library, library_load_file_native, &args);
}

CUresult cuLibraryUnload(CUlibrary library) {
    LOG_DEBUG("cuLibraryUnload");
    CUresult res;
    module_load_lock();
    pthread_cleanup_push(unlock_module_load_cleanup, NULL);
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuLibraryUnload, library);
    if (res == CUDA_SUCCESS && library != NULL) {
        module_library_unloaded(library);
    }
    pthread_cleanup_pop(1);
    return res;
}

CUresult cuLibraryGetKernel(CUkernel *pKernel, CUlibrary library, const char *name) {
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuLibraryGetKernel, pKernel, library, name);
    if (res == CUDA_SUCCESS && pKernel != NULL && !module_kernel_register(*pKernel, library)) {
        /* An untracked kernel's first launch would place memory uncharged. */
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    return res;
}

#if CUDA_VERSION >= 12040
CUresult cuLibraryEnumerateKernels(CUkernel *kernels, unsigned int numKernels, CUlibrary lib) {
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuLibraryEnumerateKernels,
                                      kernels, numKernels, lib);
    if (res == CUDA_SUCCESS && kernels != NULL) {
        /* The driver fills only as many entries as the library has kernels
         * and leaves the rest of the buffer as it was, where another
         * library's kernels may still be. If the count is unknown, none is
         * registered rather than one under the wrong library. */
        unsigned int count = 0;
        if (CUDA_FIND_ENTRY(cuda_library_entry, cuLibraryGetKernelCount) == NULL ||
            CUDA_OVERRIDE_CALL(cuda_library_entry, cuLibraryGetKernelCount,
                               &count, lib) != CUDA_SUCCESS) {
            count = 0;
        }
        if (count > numKernels) {
            count = numKernels;
        }
        for (unsigned int i = 0; i < count; i++) {
            if (!module_kernel_register(kernels[i], lib)) {
                return CUDA_ERROR_OUT_OF_MEMORY;
            }
        }
    }
    return res;
}
#endif

typedef struct {
    CUfunction *pFunc;
    CUkernel kernel;
} kernel_get_function_args_t;

static CUresult kernel_get_function_native(void *arg) {
    kernel_get_function_args_t *a = (kernel_get_function_args_t *)arg;
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuKernelGetFunction, a->pFunc, a->kernel);
}

CUresult cuKernelGetFunction(CUfunction *pFunc, CUkernel kernel) {
    kernel_get_function_args_t args = {pFunc, kernel};
    return module_kernel_first_use(kernel, NULL, kernel_get_function_native, &args);
}

static CUresult library_get_global_native(void *arg) {
    get_global_args_t *a = (get_global_args_t *)arg;
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuLibraryGetGlobal, a->dptr, a->bytes,
                              (CUlibrary)a->handle, a->name);
}

/* With lazy loading a library's globals are placed in the current context
 * by the first lookup of one, which may come before any kernel launch.  The
 * library is tracked as its own "kernel", so that first lookup per context
 * is sampled and charged to it like a first launch. */
CUresult cuLibraryGetGlobal(CUdeviceptr *dptr, size_t *bytes, CUlibrary library,
                            const char *name) {
    get_global_args_t args = {dptr, bytes, (void *)library, name};
    if (library == NULL) {
        return library_get_global_native(&args);
    }
    if (!module_kernel_register(library, library)) {
        /* Untracked, its first lookup would place the globals uncharged. */
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    return module_kernel_first_use(library, NULL, library_get_global_native, &args);
}
#endif

/* Runs call, which may be the first use of a library kernel in the current
 * context.  Only that first use is sampled (one NVML query per kernel and
 * context); every later call costs a table lookup.  The memory the driver
 * places is charged to the kernel's library even past the limit, since it
 * cannot be taken back without unloading the whole library. */
#define KERNEL_SEEN_SLOTS 64
typedef struct {
    const void *kernel;
    CUcontext ctx;
    uint64_t gen;
} kernel_seen_t;
/* Launches this thread already knows need no sampling, so a repeat launch
 * takes no lock. A slot is only trusted while the generation is unchanged. */
static _Thread_local kernel_seen_t kernel_seen[KERNEL_SEEN_SLOTS];

static kernel_seen_t *kernel_seen_slot(const void *kernel, CUcontext ctx) {
    uintptr_t h = ((uintptr_t)kernel >> 4) ^ ((uintptr_t)ctx >> 4);
    return &kernel_seen[h % KERNEL_SEEN_SLOTS];
}

/* A CUkernel launched on a stream runs in the stream's context; the NULL and
 * per-thread default streams use the current context.  If the stream's
 * context cannot be read, the current one is used as before. */
static int launch_context(CUstream stream, CUcontext *ctx) {
    if (stream != NULL && stream != CU_STREAM_LEGACY && stream != CU_STREAM_PER_THREAD &&
        CUDA_FIND_ENTRY(cuda_library_entry, cuStreamGetCtx) != NULL &&
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuStreamGetCtx, stream, ctx) == CUDA_SUCCESS &&
        *ctx != NULL) {
        return 1;
    }
    return current_context(ctx);
}

CUresult module_kernel_first_use(const void *kernel, CUstream stream,
                                 CUresult (*call)(void *), void *arg) {
    CUcontext ctx;
    /* Programs that never use the library API pay one atomic load per launch. */
    if (!module_kernels_tracked() || !launch_context(stream, &ctx)) {
        return call(arg);
    }
    uint64_t gen = module_kernel_generation();
    kernel_seen_t *seen = kernel_seen_slot(kernel, ctx);
    if (seen->kernel == kernel && seen->ctx == ctx && seen->gen == gen) {
        return call(arg);
    }
    if (!module_kernel_unused(kernel, ctx, NULL)) {
        *seen = (kernel_seen_t){kernel, ctx, gen};
        return call(arg);
    }
    module_load_scope_t scope = {0};
    CUresult res;
    scope.kernel = kernel;
    /* Reserved before the driver places anything, so the charge for what it
     * places can always be refunded. */
    scope.record = module_record_reserve();
    if (scope.record == NULL) {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    /* Sampling reads the current context's device, so make the launch
     * context current while this use is accounted. */
    CUcontext cur;
    if (!current_context(&cur) || cur != ctx) {
        if (CUDA_FIND_ENTRY(cuda_library_entry, cuCtxPushCurrent_v2) == NULL ||
            CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxPushCurrent_v2, ctx) != CUDA_SUCCESS) {
            LOG_WARN("cannot make the launch context current, skipping kernel accounting");
            module_record_discard(scope.record);
            return call(arg);
        }
        scope.ctx_pushed = 1;
    }
    pthread_cleanup_push(module_load_scope_cleanup, &scope);
    begin_module_load(&scope, 1, 1);
    /* Another thread may have used it while this one waited for the lock. */
    if (scope.ctx == NULL || scope.kernel_used || scope.library == NULL) {
        module_load_scope_cleanup(&scope);
        res = call(arg);
    } else {
        heap_settle_unread_limit(&scope);
        /* A heap backed outside any sample needs nothing taken out of one. */
        scope.heap_unbacked = module_heap_unbacked(scope.ctx, scope.ctx_id, scope.dev);
        if (scope.heap_unbacked > 0) {
            /* When it cannot be told whether the heap is backed already, the
             * heap may be backed before this sample or by this launch, and
             * taking its charge out could take out code. The use is then
             * charged as measured, and the heap keeps its charge. */
            int backed = malloc_heap_backed();
            if (backed == 1) {
                module_heap_unbacked_set(scope.ctx, scope.ctx_id, scope.dev, 0);
            }
            if (backed != 0) {
                scope.heap_unbacked = 0;
            }
        }
        res = call(arg);
        res = finish_code_load(&scope, (void *)scope.library, res, NULL);
    }
    pthread_cleanup_pop(1);
    return res;
}

/* A kernel that needs more local memory per thread than the stack limit makes
 * the driver raise the limit at launch, with memory behind it for every
 * resident thread, and keep it until the context goes away. Make that raise
 * through cuCtxSetLimit before the launch instead, so it is charged like one
 * the program asked for, and a raise past the quota refuses the launch.
 *
 * Each thread remembers which kernels are covered in which context, so a
 * repeat launch costs a table lookup. A first use of a library kernel is left
 * alone: module_kernel_first_use samples that launch, the raise included, and
 * reading the kernel's attribute here could load it outside that sample.
 * While a capture is in progress nothing is changed, because a limit change
 * could invalidate it; the launch then grows the limit as without HAMi.
 *
 * The driver rejects a launch past the device or kernel limits (launch_rejected)
 * before it touches the stack, so such a launch is passed through unchanged.
 * Any other launch the driver rejects after the raise gets the old limit back
 * from launch_finish_local_memory, which refunds the charge. */
#define LAUNCH_STACK_SLOTS 64
typedef struct {
    CUfunction f;
    uint64_t gen;
    int local;       /* local bytes per thread the kernel needs */
    CUcontext ctx;   /* context whose stack limit already covers it */
} launch_stack_seen_t;
static _Thread_local launch_stack_seen_t launch_stack_seen[LAUNCH_STACK_SLOTS];

static uint64_t launch_stack_generation(void) {
    /* Both only grow: the kernel one on unloads and context teardown. */
    return module_kernel_generation() + atomic_load(&stack_limit_gen);
}

/* What raising the stack from `from` to `to` bytes per thread costs: the
 * driver backs the stack of every thread the device can hold at once (210 MiB
 * for 1 KiB to 8 KiB on an RTX 4050, 2.5 GiB for 1 KiB to 64 KiB on a T4, as
 * measured). Charged when the raise itself cannot be measured. Reads the
 * current context's device; 0 if it cannot. */
static int64_t stack_growth_estimate(size_t from, size_t to) {
    CUdevice dev;
    int sms = 0;
    int threads = 0;
    if (to <= from || CUDA_FIND_ENTRY(cuda_library_entry, cuDeviceGetAttribute) == NULL ||
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetDevice, &dev) != CUDA_SUCCESS ||
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuDeviceGetAttribute, &sms,
                           CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) != CUDA_SUCCESS ||
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuDeviceGetAttribute, &threads,
                           CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR,
                           dev) != CUDA_SUCCESS ||
        sms <= 0 || threads <= 0) {
        return 0;
    }
    return (int64_t)(to - from) * sms * threads;
}

/* Stack growth charged ahead of launches while another stream captures,
 * per context, under the module-load lock. Launches that need the same
 * growth before the first one runs share one charge; it is refunded only
 * when every launch that used it was rejected. */
#define STACK_PENDING_SLOTS 16
typedef struct {
    CUcontext ctx;
    cuuint64_t ctx_id;
    size_t covered;  /* stack bytes per thread already charged */
    size_t base;     /* the stack before the first of those charges */
    int64_t charged; /* what the shared launches were charged */
    CUdevice dev;
    int users;       /* reserved launches not yet finished */
    int succeeded;   /* one of them ran */
} stack_pending_t;
static stack_pending_t stack_pending[STACK_PENDING_SLOTS];

/* With create, takes a free slot; NULL when the context has none (its
 * launches are then charged one by one). */
static stack_pending_t *stack_pending_find(CUcontext ctx, cuuint64_t ctx_id, int create) {
    stack_pending_t *p = &stack_pending[((uintptr_t)ctx >> 4) % STACK_PENDING_SLOTS];
    if (p->ctx == ctx && p->ctx_id == ctx_id) {
        return p;
    }
    if (!create || p->users > 0) {
        return NULL;
    }
    *p = (stack_pending_t){ctx, ctx_id, 0, 0, 0, 0, 0, 0};
    return p;
}

static void stack_pending_clear(CUcontext ctx, cuuint64_t ctx_id) {
    stack_pending_t *p = stack_pending_find(ctx, ctx_id, 0);
    if (p != NULL) {
        p->covered = 0;
    }
}

/* While another stream is capturing, changing a limit could invalidate that
 * capture, so the growth the launch will cause is charged without one, from
 * the estimate. Runs under the module-load lock like a limit change, so it is
 * ordered with them. */
static CUresult charge_stack_growth(CUcontext ctx, size_t need, launch_stack_raise_t *raise) {
    CUresult res = CUDA_SUCCESS;
    size_t stack = 0;
    CUdevice dev;
    module_load_lock();
    if (CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetLimit, &stack,
                           CU_LIMIT_STACK_SIZE) == CUDA_SUCCESS && need > stack &&
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetDevice, &dev) == CUDA_SUCCESS) {
        cuuint64_t ctx_id = graph_context_id(ctx);
        stack_pending_t *p = stack_pending_find(ctx, ctx_id, raise != NULL);
        size_t base = p != NULL && p->covered > stack ? p->covered : stack;
        int64_t est = need > base ? stack_growth_estimate(base, need) : 0;
        if (est > 0) {
            if (module_prepare_limit_entry(ctx, ctx_id, dev) != 0) {
                res = CUDA_ERROR_OUT_OF_MEMORY;
            } else {
                res = module_adjust_limit_reserve(ctx, ctx_id, dev, est, 0);
            }
            if (res != CUDA_SUCCESS) {
                count_memory_refusal(dev);
                est = 0;
            }
        }
        if (res == CUDA_SUCCESS && raise != NULL && (est > 0 || base > stack)) {
            raise->estimated = est;
            raise->ctx = ctx;
            raise->ctx_id = ctx_id;
            raise->dev = dev;
            if (p != NULL) {
                if (p->users == 0) {
                    p->base = stack;
                    p->charged = 0;
                }
                if (need > p->covered) {
                    p->covered = need;
                }
                p->charged += est;
                p->dev = dev;
                p->users++;
                raise->pending = 1;
            }
        }
    }
    module_load_unlock();
    return res;
}

static int launch_geometry_empty(const launch_geometry_t *geo) {
    return geo != NULL && (geo->grid[0] == 0 || geo->grid[1] == 0 || geo->grid[2] == 0 ||
                           geo->block[0] == 0 || geo->block[1] == 0 || geo->block[2] == 0);
}

static int launch_geometry_cooperative(const launch_geometry_t *geo) {
    if (geo->cooperative) {
        return 1;
    }
    for (unsigned int i = 0; geo->attrs != NULL && i < geo->num_attrs; i++) {
        if (geo->attrs[i].id == CU_LAUNCH_ATTRIBUTE_COOPERATIVE &&
            geo->attrs[i].value.cooperative) {
            return 1;
        }
    }
    return 0;
}

static int device_attribute(CUdevice_attribute attr, CUdevice dev, int *value) {
    return CUDA_FIND_ENTRY(cuda_library_entry, cuDeviceGetAttribute) != NULL &&
           CUDA_OVERRIDE_CALL(cuda_library_entry, cuDeviceGetAttribute, value, attr, dev) ==
               CUDA_SUCCESS;
}

/* An attribute of f, which the CUDA runtime passes as a CUkernel. */
static int kernel_attribute(CUfunction f, CUfunction_attribute attr, CUdevice dev, int *value) {
    if (CUDA_OVERRIDE_CALL(cuda_library_entry, cuFuncGetAttribute, value, attr, f) ==
        CUDA_SUCCESS) {
        return 1;
    }
#if CUDA_VERSION >= 12000
    return CUDA_FIND_ENTRY(cuda_library_entry, cuKernelGetAttribute) != NULL &&
           CUDA_OVERRIDE_CALL(cuda_library_entry, cuKernelGetAttribute, value, attr,
                              (CUkernel)f, dev) == CUDA_SUCCESS;
#else
    (void)dev;
    return 0;
#endif
}

/* Whether the driver refuses the launch before it touches the stack: a block
 * or grid past the device limits, more threads per block than the kernel
 * allows (its __launch_bounds__ or the device maximum), more dynamic shared
 * memory than the kernel may use, or a cooperative grid larger than the
 * device holds at once. Such a launch is left to the driver, which returns
 * its own error, instead of a raise for it being refused or charged. A limit
 * that cannot be read does not refuse. Reads the current context's device. */
static int launch_rejected(CUfunction f, const launch_geometry_t *geo) {
    static const CUdevice_attribute dims[6] = {
        CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y,
        CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
        CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z,
    };
    CUdevice dev;
    if (geo == NULL || CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetDevice, &dev) !=
                           CUDA_SUCCESS) {
        return 0;
    }
    const unsigned int size[6] = {geo->block[0], geo->block[1], geo->block[2],
                                  geo->grid[0], geo->grid[1], geo->grid[2]};
    int limit;
    for (int i = 0; i < 6; i++) {
        if (device_attribute(dims[i], dev, &limit) && limit > 0 && size[i] > (unsigned int)limit) {
            return 1;
        }
    }
    uint64_t threads = (uint64_t)geo->block[0] * geo->block[1] * geo->block[2];
    if (kernel_attribute(f, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, dev, &limit) && limit > 0 &&
        threads > (uint64_t)limit) {
        return 1;
    }
    if (kernel_attribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, dev, &limit) &&
        limit >= 0 && geo->shared > (unsigned int)limit) {
        return 1;
    }
    int per_sm = 0;
    int sms = 0;
    if (threads <= INT_MAX && launch_geometry_cooperative(geo) &&
        CUDA_FIND_ENTRY(cuda_library_entry, cuOccupancyMaxActiveBlocksPerMultiprocessor) != NULL &&
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuOccupancyMaxActiveBlocksPerMultiprocessor,
                           &per_sm, f, (int)threads, (size_t)geo->shared) == CUDA_SUCCESS &&
        device_attribute(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev, &sms) && sms > 0) {
        uint64_t blocks = (uint64_t)geo->grid[0] * geo->grid[1] * geo->grid[2];
        if (blocks > (uint64_t)per_sm * (uint64_t)sms) {
            return 1;
        }
    }
    return 0;
}

/* Raises the stack for a kernel in the current context, the launch context. */
static CUresult raise_stack_for_launch(CUfunction f, const launch_geometry_t *geo, CUcontext ctx,
                                       size_t need, uint64_t gen, int other_capture,
                                       launch_stack_raise_t *raise, int *covered) {
    *covered = 0;
    if (other_capture) {
        return launch_rejected(f, geo) ? CUDA_SUCCESS : charge_stack_growth(ctx, need, raise);
    }
    size_t stack = 0;
    if (CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetLimit, &stack,
                           CU_LIMIT_STACK_SIZE) != CUDA_SUCCESS) {
        return CUDA_SUCCESS;
    }
    uint64_t expect = gen;
    if (need > stack && launch_rejected(f, geo)) {
        return CUDA_SUCCESS;
    }
    if (need > stack) {
        uint64_t limit_before = atomic_load(&stack_limit_gen);
        int64_t charged = 0;
        CUresult res = set_limit_accounted(CU_LIMIT_STACK_SIZE, need,
                                           stack_growth_estimate(stack, need), &charged);
        if (res == CUDA_ERROR_OUT_OF_MEMORY) {
            return res;
        }
        if (res != CUDA_SUCCESS) {
            /* Leave it to the launch, as without HAMi. */
            LOG_WARN("could not raise the stack limit to %zu for a launch: %d", need, res);
            return CUDA_SUCCESS;
        }
        if (raise != NULL) {
            raise->raised = 1;
            raise->old_stack = stack;
            raise->new_stack = need;
            raise->ctx = ctx;
            raise->charged = charged;
            raise->ctx_id = graph_context_id(ctx);
            if (CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetDevice, &raise->dev) !=
                CUDA_SUCCESS) {
                raise->charged = 0;
            }
            /* Only this raise ran since limit_before: a rollback may undo it. */
            raise->limit_gen = atomic_load(&stack_limit_gen) == limit_before + 1
                                   ? limit_before + 1 : 0;
        }
        expect = gen + 1;
    }
    /* Cache the coverage only if nothing changed the limit or unloaded a
     * module since gen was read, so it describes the stack checked here. */
    *covered = launch_stack_generation() == expect;
    return CUDA_SUCCESS;
}

/* The device of a launch context, which need not be current. */
static int launch_context_device(CUcontext ctx, CUdevice *dev) {
    CUcontext cur;
    if (current_context(&cur) && cur == ctx) {
        return CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetDevice, dev) == CUDA_SUCCESS;
    }
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuCtxPushCurrent_v2) == NULL ||
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxPushCurrent_v2, ctx) != CUDA_SUCCESS) {
        return 0;
    }
    int ok = CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetDevice, dev) == CUDA_SUCCESS;
    CUcontext popped;
    CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxPopCurrent_v2, &popped);
    return ok;
}

CUresult launch_reserve_local_memory(CUfunction f, CUstream stream, const launch_geometry_t *geo,
                                     launch_stack_raise_t *raise) {
    if (raise != NULL) {
        memset(raise, 0, sizeof(*raise));
    }
    if (f == NULL || launch_geometry_empty(geo) ||
        CUDA_FIND_ENTRY(cuda_library_entry, cuFuncGetAttribute) == NULL ||
        CUDA_FIND_ENTRY(cuda_library_entry, cuCtxGetLimit) == NULL) {
        return CUDA_SUCCESS;
    }
    uint64_t gen = launch_stack_generation();
    launch_stack_seen_t *seen = &launch_stack_seen[((uintptr_t)f >> 4) % LAUNCH_STACK_SLOTS];
    CUcontext ctx = NULL;
    if (seen->f != f || seen->gen != gen) {
        if (!launch_context(stream, &ctx)) {
            return CUDA_SUCCESS;
        }
        if (module_kernels_tracked() && module_kernel_unused(f, ctx, NULL)) {
            return CUDA_SUCCESS;
        }
        int local = 0;
        if (CUDA_OVERRIDE_CALL(cuda_library_entry, cuFuncGetAttribute, &local,
                               CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f) != CUDA_SUCCESS) {
            local = 0;
#if CUDA_VERSION >= 12000
            /* The runtime launches library kernels by their CUkernel, which
             * cuFuncGetAttribute rejects. */
            CUdevice dev;
            if (CUDA_FIND_ENTRY(cuda_library_entry, cuKernelGetAttribute) == NULL ||
                !launch_context_device(ctx, &dev) ||
                CUDA_OVERRIDE_CALL(cuda_library_entry, cuKernelGetAttribute, &local,
                                   CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, (CUkernel)f,
                                   dev) != CUDA_SUCCESS) {
                local = 0;
            }
#endif
        }
        *seen = (launch_stack_seen_t){f, gen, local, NULL};
    }
    if (seen->local <= 0) {
        return CUDA_SUCCESS;
    }
    if (ctx == NULL && !launch_context(stream, &ctx)) {
        return CUDA_SUCCESS;
    }
    if (seen->ctx == ctx) {
        return CUDA_SUCCESS;
    }
    /* A launch into a capturing stream is recorded, not run: the stack grows
     * when the graph runs (left to graph launch accounting). */
    CUstreamCaptureStatus cap = CU_STREAM_CAPTURE_STATUS_NONE;
    cuuint64_t cap_id;
    CUgraph cap_graph;
    if (graph_capture_info(stream, &cap, &cap_id, &cap_graph) == CUDA_SUCCESS &&
        cap != CU_STREAM_CAPTURE_STATUS_NONE) {
        return CUDA_SUCCESS;
    }
    int other_capture = graph_capture_in_progress();
    /* Limits are read and set on the current context: make the launch
     * context current for the reservation. */
    CUcontext cur;
    int pushed = 0;
    if (!current_context(&cur) || cur != ctx) {
        if (CUDA_FIND_ENTRY(cuda_library_entry, cuCtxPushCurrent_v2) == NULL ||
            CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxPushCurrent_v2, ctx) != CUDA_SUCCESS) {
            LOG_WARN("cannot make the launch context current, leaving its stack to the launch");
            return CUDA_SUCCESS;
        }
        pushed = 1;
    }
    int covered = 0;
    CUresult res = raise_stack_for_launch(f, geo, ctx, (size_t)seen->local, gen, other_capture,
                                          raise, &covered);
    if (pushed) {
        CUcontext popped;
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxPopCurrent_v2, &popped);
    }
    if (res == CUDA_SUCCESS && covered) {
        *seen = (launch_stack_seen_t){f, launch_stack_generation(), seen->local, ctx};
    }
    return res;
}

/* Ends a launch's use of growth charged while another stream captured: a
 * rejected launch refunds it only if no launch that shared it ran. */
static void finish_pending_growth(const launch_stack_raise_t *raise, CUresult res) {
    module_load_lock();
    stack_pending_t *p = raise->pending
                             ? stack_pending_find(raise->ctx, raise->ctx_id, 0) : NULL;
    int64_t refund = 0;
    if (p != NULL) {
        p->users--;
        if (res == CUDA_SUCCESS) {
            p->succeeded = 1;
        }
        if (p->users == 0) {
            /* The last one out: if none ran, nothing grew the stack. */
            if (!p->succeeded) {
                refund = p->charged;
                p->covered = p->base;
            }
            p->charged = 0;
            p->succeeded = 0;
        }
    } else if (res != CUDA_SUCCESS) {
        refund = raise->estimated;
    }
    if (refund > 0) {
        module_adjust_limit_reserve(raise->ctx, raise->ctx_id, raise->dev, -refund, 0);
    }
    module_load_unlock();
}

/* A launch the driver rejected did not need the raise made for it: put the
 * old limit back and refund what the raise was charged. A limit someone
 * changed since the raise is theirs and stays. Returns the launch result. */
CUresult launch_finish_local_memory(const launch_stack_raise_t *raise, CUresult res) {
    if (raise == NULL) {
        return res;
    }
    if (raise->pending || raise->estimated > 0) {
        finish_pending_growth(raise, res);
        return res;
    }
    if (res == CUDA_SUCCESS || !raise->raised || raise->limit_gen == 0) {
        return res;
    }
    CUcontext cur;
    int pushed = 0;
    if (!current_context(&cur) || cur != raise->ctx) {
        if (CUDA_FIND_ENTRY(cuda_library_entry, cuCtxPushCurrent_v2) == NULL ||
            CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxPushCurrent_v2,
                               raise->ctx) != CUDA_SUCCESS) {
            return res;
        }
        pushed = 1;
    }
    module_load_lock();
    if (atomic_load(&stack_limit_gen) == raise->limit_gen) {
        CUresult undo = CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxSetLimit,
                                           CU_LIMIT_STACK_SIZE, raise->old_stack);
        if (undo == CUDA_SUCCESS) {
            atomic_fetch_add(&stack_limit_gen, 1);
            stack_pending_clear(raise->ctx, raise->ctx_id);
            if (raise->charged > 0) {
                module_adjust_limit_reserve(raise->ctx, raise->ctx_id, raise->dev,
                                            -raise->charged, 0);
            }
        } else {
            LOG_WARN("could not restore the stack limit to %zu after a failed launch: %d",
                     raise->old_stack, undo);
        }
    }
    module_load_unlock();
    if (pushed) {
        CUcontext popped;
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxPopCurrent_v2, &popped);
    }
    return res;
}

static CUresult module_get_global_native(void *arg) {
    get_global_args_t *a = (get_global_args_t *)arg;
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuModuleGetGlobal_v2, a->dptr, a->bytes,
                              (CUmodule)a->handle, a->name);
}

/* Same as cuLibraryGetGlobal, for a module's globals. */
CUresult cuModuleGetGlobal_v2(CUdeviceptr *dptr, size_t *bytes, CUmodule hmod, const char *name) {
    get_global_args_t args = {dptr, bytes, (void *)hmod, name};
    if (hmod == NULL) {
        return module_get_global_native(&args);
    }
    if (!module_kernel_register(hmod, hmod)) {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    return module_kernel_first_use(hmod, NULL, module_get_global_native, &args);
}

CUresult cuModuleGetTexRef(CUtexref *pTexRef, CUmodule hmod, const char *name) {
    LOG_INFO("cuModuleGetTexRef");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuModuleGetTexRef,pTexRef,hmod,name);
}

CUresult cuModuleGetSurfRef(CUsurfref *pSurfRef, CUmodule hmod, const char *name) {
    LOG_INFO("cuModuleGetSurfRef");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuModuleGetSurfRef,pSurfRef,hmod,name);
}

CUresult cuLinkAddData_v2 ( CUlinkState state, CUjitInputType type, void* data, size_t size, const char* name, unsigned int  numOptions, CUjit_option* options, void** optionValues ) {
    LOG_DEBUG("into cuLinkAddData_v2");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuLinkAddData_v2,state,type,data,size,name,numOptions,options,optionValues);
}

CUresult cuLinkCreate_v2 ( unsigned int  numOptions, CUjit_option* options, void** optionValues, CUlinkState* stateOut ) {
    LOG_DEBUG("into cuLinkCreate_v2");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuLinkCreate_v2,numOptions,options,optionValues,stateOut);
}

CUresult cuLinkAddFile_v2(CUlinkState state, CUjitInputType type, const char *path,
    unsigned int numOptions, CUjit_option *options, void **optionValues) {
    LOG_DEBUG("cuLinkAddFile_v2");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuLinkAddFile_v2,state,type,path,numOptions,options,optionValues);
    }

CUresult cuLinkComplete(CUlinkState state, void **cubinOut, size_t *sizeOut) {
    LOG_DEBUG("cuLinkComplete");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuLinkComplete,state,cubinOut,sizeOut);
}

CUresult cuLinkDestroy(CUlinkState state) {
    LOG_DEBUG("cuLinkDestroy");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuLinkDestroy,state);
}

CUresult cuFuncSetCacheConfig ( CUfunction hfunc, CUfunc_cache config ){
    LOG_INFO("cuFUncSetCacheConfig");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuFuncSetCacheConfig,hfunc,config);
}

CUresult cuFuncSetSharedMemConfig(CUfunction hfunc, CUsharedconfig config) {
    LOG_INFO("cuFuncSetSharedMemConfig");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuFuncSetSharedMemConfig,hfunc,config);
}

CUresult cuFuncGetAttribute(int *pi, CUfunction_attribute attrib, CUfunction hfunc) {
    LOG_DEBUG("cuFuncGetAttribute");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuFuncGetAttribute,pi,attrib,hfunc);
}

CUresult cuFuncSetAttribute(CUfunction hfunc, CUfunction_attribute attrib, int value) {
    LOG_DEBUG("cuFuncSetAttribute");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuFuncSetAttribute,hfunc,attrib,value);
}
