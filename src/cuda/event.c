#include <pthread.h>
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
    uint64_t teardown_snapshot;
} module_load_scope_t;

static void module_load_scope_cleanup(void *arg) {
    module_load_scope_t *scope = (module_load_scope_t *)arg;
    if (scope->graph_quiesced) {
        module_graph_quiesce_leave();
        scope->graph_quiesced = 0;
    }
    if (scope->locked) {
        module_load_unlock();
        scope->locked = 0;
    }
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

static void begin_module_load(module_load_scope_t *scope, int attempts) {
    /* module_load_lock protects the warning state across all cuModuleLoad* calls. */
    static int pre_load_failed[CUDA_DEVICE_MAX_COUNT];

    memset(scope, 0, sizeof(*scope));
    scope->dev = -1;
    ENSURE_RUNNING();
    module_load_lock();
    scope->locked = 1;
    module_graph_quiesce_enter();
    scope->graph_quiesced = 1;
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuCtxGetCurrent) != NULL &&
        CUDA_FIND_ENTRY(cuda_library_entry, cuCtxGetDevice) != NULL &&
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetCurrent, &scope->ctx) == CUDA_SUCCESS &&
        scope->ctx != NULL &&
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetDevice, &scope->dev) == CUDA_SUCCESS) {
        scope->ctx_id = graph_context_id(scope->ctx);
        scope->sampled = sample_with_retry(scope->dev, attempts, &scope->before,
                                           &scope->teardown_snapshot) == 0;
        int valid_dev = scope->dev >= 0 && scope->dev < CUDA_DEVICE_MAX_COUNT;
        if (!scope->sampled && (!valid_dev || !pre_load_failed[scope->dev])) {
            LOG_WARN("failed to sample pre-load GPU memory on dev=%d, skipping module accounting", scope->dev);
        }
        if (valid_dev) {
            pre_load_failed[scope->dev] = !scope->sampled;
        }
    }
}

static CUresult finish_module_load(module_load_scope_t *scope,
                                   CUmodule *module, CUresult res) {
    if (res != CUDA_SUCCESS || module == NULL || *module == NULL || !scope->sampled) {
        module_load_scope_cleanup(scope);
        return res;
    }
    /* Keep post-load sampling and admission/rollback atomic under cancel so a
     * loaded module cannot remain resident without a quota charge. */
    allocator_no_cancel_enter();
    int64_t after = 0;
    size_t size = 0;
    if (sample_unaccounted_self_bytes(scope->dev, &after, NULL) == 0) {
        if (after > scope->before) {
            size = (size_t)(after - scope->before);
        }
    } else {
        LOG_WARN("failed to sample post-load GPU memory on dev=%d", scope->dev);
    }
    if (scope->graph_quiesced) {
        module_graph_quiesce_leave();
        scope->graph_quiesced = 0;
    }
    if (size > 0) {
        CUresult admit_res = module_admit_loaded(*module, scope->ctx,
                                                 scope->ctx_id, scope->dev, size);
        if (admit_res != CUDA_SUCCESS) {
            if (CUDA_FIND_ENTRY(cuda_library_entry, cuModuleUnload) != NULL) {
                CUresult unload_res = CUDA_OVERRIDE_CALL(cuda_library_entry,
                                                         cuModuleUnload, *module);
                if (unload_res != CUDA_SUCCESS) {
                    LOG_WARN("failed to roll back rejected module load: %d", unload_res);
                }
            }
            *module = NULL;
            module_load_scope_cleanup(scope);
            allocator_no_cancel_leave();
            return admit_res;
        }
    }
    module_load_scope_cleanup(scope);
    allocator_no_cancel_leave();
    return CUDA_SUCCESS;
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

/* A change that cannot be measured after retries, or whose samples a context
 * teardown may have changed, stays as the driver made it and is not charged.
 * The context keeps what earlier changes were charged: that memory may still
 * be resident, and the charge is refunded when the context is destroyed.
 * Accounting fails
 * the call only when a measured raise does not fit the quota and the old limit
 * can be put back; if it cannot, the raise stays and is charged even over
 * quota. */
static CUresult finish_limit_change(module_load_scope_t *scope, CUlimit limit,
                                    int have_old, size_t old_value, CUresult res) {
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
    if (!measured) {
        if (scope->ctx != NULL && scope->dev >= 0) {
            LOG_WARN("could not measure limit %d on dev=%d; the change is not charged",
                     (int)limit, scope->dev);
        }
    } else {
        int64_t delta = after - scope->before;
        if (delta != 0) {
            CUresult admit_res = module_adjust_limit_reserve(scope->ctx, scope->ctx_id,
                                                             scope->dev, delta, 0);
            if (admit_res != CUDA_SUCCESS) {
                if (restore_limit(limit, have_old, old_value)) {
                    res = admit_res;
                    /* Counted only here: when the old limit cannot be
                     * restored, the raise is charged and the call succeeds. */
                    count_memory_refusal(scope->dev);
                } else {
                    LOG_WARN("limit %d stays raised; charging it over quota", (int)limit);
                    module_adjust_limit_reserve(scope->ctx, scope->ctx_id,
                                                scope->dev, delta, 1);
                }
            }
        }
    }
    module_load_scope_cleanup(scope);
    allocator_no_cancel_leave();
    return res;
}

/* A context limit can hold device memory as soon as it is set: raising
 * CU_LIMIT_STACK_SIZE backs the new stack for every resident thread. Sample
 * the change like a module load and charge it to the context; when the charge
 * does not fit, restore the previous limit and report out of memory. */
CUresult cuCtxSetLimit(CUlimit limit, size_t value) {
    LOG_DEBUG("cuCtxSetLimit limit=%d value=%zu", (int)limit, value);
    if (!limit_reserves_memory(limit)) {
        return CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxSetLimit, limit, value);
    }
    size_t old_value = 0;
    int have_old;
    module_load_scope_t scope = {0};
    CUresult res;
    pthread_cleanup_push(module_load_scope_cleanup, &scope);
    begin_module_load(&scope, LIMIT_SAMPLE_ATTEMPTS);
    /* Read the old limit under the lock, so a rollback restores the limit
     * another thread may have just set instead of an older one. */
    have_old = CUDA_FIND_ENTRY(cuda_library_entry, cuCtxGetLimit) != NULL &&
               CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetLimit, &old_value, limit) ==
                   CUDA_SUCCESS;
    if (scope.ctx != NULL && scope.dev >= 0 &&
        module_prepare_limit_entry(scope.ctx, scope.ctx_id, scope.dev) != 0) {
        /* Without an entry a charge would have no owner to refund it. */
        LOG_WARN("no memory to track limit %d on dev=%d; leaving it unchanged",
                 (int)limit, scope.dev);
        res = CUDA_ERROR_OUT_OF_MEMORY;
    } else {
        res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxSetLimit, limit, value);
        res = finish_limit_change(&scope, limit, have_old, old_value, res);
    }
    pthread_cleanup_pop(1);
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
    begin_module_load(&scope, 1);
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
    begin_module_load(&scope, 1);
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
    begin_module_load(&scope, 1);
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
    begin_module_load(&scope, 1);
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
        module_release_unloaded(hmod);
    }
    pthread_cleanup_pop(1);
    return res;
}

CUresult cuModuleGetGlobal_v2(CUdeviceptr *dptr, size_t *bytes, CUmodule hmod, const char *name) {
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuModuleGetGlobal_v2,dptr,bytes,hmod,name);
    return res;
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
