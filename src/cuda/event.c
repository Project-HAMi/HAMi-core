#include <pthread.h>
#include <string.h>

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
    /* Set for a kernel's first use: begin_module_load checks it again under
     * the lock and skips sampling if another thread already used it here. */
    const void *kernel;
    const void *library;
    int kernel_used;
    /* The launch context was pushed for the accounting and must be popped. */
    int ctx_pushed;
    /* An eager library load, placed in every context of the device. */
    int every_context;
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
    if (scope->ctx_pushed) {
        CUcontext popped;
        CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxPopCurrent_v2, &popped);
        scope->ctx_pushed = 0;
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

static int sample_unaccounted_self_bytes(CUdevice dev, int64_t *out) {
    int32_t hostpid = 0;
    uint64_t tracked = 0;
    uint64_t nvml_used = 0;
    int ret = -1;
    memory_sampling_enter();
    pthread_cleanup_push(leave_memory_sampling_cleanup, NULL);
    if (get_self_device_memory_snapshot(dev, &hostpid, &tracked) == 0 &&
        get_process_gpu_memory(hostpid, dev, &nvml_used) == 0) {
        *out = (int64_t)nvml_used - (int64_t)tracked;
        ret = 0;
    }
    pthread_cleanup_pop(1);
    return ret;
}

static void begin_module_load(module_load_scope_t *scope) {
    /* module_load_lock protects the warning state across all cuModuleLoad* calls. */
    static int pre_load_failed[CUDA_DEVICE_MAX_COUNT];

    const void *kernel = scope->kernel;
    int ctx_pushed = scope->ctx_pushed;
    memset(scope, 0, sizeof(*scope));
    scope->kernel = kernel;
    scope->ctx_pushed = ctx_pushed;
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
        if (scope->kernel != NULL &&
            !module_kernel_unused(scope->kernel, scope->ctx, &scope->library)) {
            scope->kernel_used = 1;
            return;
        }
        scope->ctx_id = graph_context_id(scope->ctx);
        scope->sampled = sample_unaccounted_self_bytes(scope->dev, &scope->before) == 0;
        int valid_dev = scope->dev >= 0 && scope->dev < CUDA_DEVICE_MAX_COUNT;
        if (!scope->sampled && (!valid_dev || !pre_load_failed[scope->dev])) {
            LOG_WARN("failed to sample pre-load GPU memory on dev=%d, skipping module accounting", scope->dev);
        }
        if (valid_dev) {
            pre_load_failed[scope->dev] = !scope->sampled;
        }
    }
}

/* Samples after the native call and charges what it placed to handle.  A load
 * that would pass the limit is undone with rollback.  With rollback NULL the
 * memory is already in use and cannot be undone, so it is charged anyway and
 * the limit refuses the next allocation instead. */
static CUresult finish_code_load(module_load_scope_t *scope, void *handle, CUresult res,
                                 CUresult (*rollback)(void *)) {
    if (res != CUDA_SUCCESS || handle == NULL || !scope->sampled) {
        module_load_scope_cleanup(scope);
        return res;
    }
    /* Keep post-load sampling and admission/rollback atomic under cancel so a
     * loaded module cannot remain resident without a quota charge. */
    allocator_no_cancel_enter();
    int64_t after = 0;
    size_t size = 0;
    if (sample_unaccounted_self_bytes(scope->dev, &after) == 0) {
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
    if (size > 0 && rollback == NULL) {
        module_charge_resident((CUmodule)handle, scope->ctx, scope->ctx_id, scope->dev, size);
    } else if (size > 0) {
        CUresult admit_res = scope->every_context
            ? module_admit_library_load((CUmodule)handle, scope->ctx, scope->ctx_id,
                                        scope->dev, size)
            : module_admit_loaded((CUmodule)handle, scope->ctx, scope->ctx_id,
                                  scope->dev, size);
        if (admit_res != CUDA_SUCCESS) {
            CUresult unload_res = rollback(handle);
            if (unload_res != CUDA_SUCCESS) {
                LOG_WARN("failed to roll back rejected module load: %d", unload_res);
            }
            module_load_scope_cleanup(scope);
            allocator_no_cancel_leave();
            return admit_res;
        }
    }
    module_load_scope_cleanup(scope);
    allocator_no_cancel_leave();
    return CUDA_SUCCESS;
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
    begin_module_load(&scope);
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
    begin_module_load(&scope);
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
    begin_module_load(&scope);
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
    begin_module_load(&scope);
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

static int current_context(CUcontext *ctx) {
    *ctx = NULL;
    return CUDA_FIND_ENTRY(cuda_library_entry, cuCtxGetCurrent) != NULL &&
           CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetCurrent, ctx) == CUDA_SUCCESS &&
           *ctx != NULL;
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

/* With eager loading a library is placed in every context at once; with
 * lazy loading only in the context where a kernel is first used. */
static int eager_loading(void) {
    CUmoduleLoadingMode mode;
    return CUDA_FIND_ENTRY(cuda_library_entry, cuModuleGetLoadingMode) != NULL &&
           CUDA_OVERRIDE_CALL(cuda_library_entry, cuModuleGetLoadingMode, &mode) ==
               CUDA_SUCCESS &&
           mode == CU_MODULE_EAGER_LOADING;
}

static CUresult finish_library_load(module_load_scope_t *scope,
                                    CUlibrary *library, CUresult res) {
    void *handle = (res == CUDA_SUCCESS && library != NULL) ? (void *)*library : NULL;
    scope->every_context = eager_loading();
    CUresult out = finish_code_load(scope, handle, res, unload_library_native);
    if (res == CUDA_SUCCESS && out != CUDA_SUCCESS && library != NULL) {
        *library = NULL;
    }
    return out;
}

CUresult cuLibraryLoadData(CUlibrary *library, const void *code, CUjit_option *jitOptions,
                           void **jitOptionsValues, unsigned int numJitOptions,
                           CUlibraryOption *libraryOptions, void **libraryOptionValues,
                           unsigned int numLibraryOptions) {
    LOG_DEBUG("cuLibraryLoadData library=%p", library);
    CUcontext ctx;
    if (!current_context(&ctx)) {
        /* Nothing to sample. A runtime loads its library before it creates
         * its context, which places the library and is charged as context
         * memory; starting HAMi here would size the context without it. */
        return CUDA_OVERRIDE_CALL(cuda_library_entry, cuLibraryLoadData, library, code,
                                  jitOptions, jitOptionsValues, numJitOptions,
                                  libraryOptions, libraryOptionValues, numLibraryOptions);
    }
    module_load_scope_t scope = {0};
    CUresult res;
    pthread_cleanup_push(module_load_scope_cleanup, &scope);
    begin_module_load(&scope);
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuLibraryLoadData, library, code,
                             jitOptions, jitOptionsValues, numJitOptions,
                             libraryOptions, libraryOptionValues, numLibraryOptions);
    res = finish_library_load(&scope, library, res);
    pthread_cleanup_pop(1);
    return res;
}

CUresult cuLibraryLoadFromFile(CUlibrary *library, const char *fileName, CUjit_option *jitOptions,
                               void **jitOptionsValues, unsigned int numJitOptions,
                               CUlibraryOption *libraryOptions, void **libraryOptionValues,
                               unsigned int numLibraryOptions) {
    LOG_DEBUG("cuLibraryLoadFromFile fileName=%s", fileName != NULL ? fileName : "(null)");
    CUcontext ctx;
    if (!current_context(&ctx)) {
        return CUDA_OVERRIDE_CALL(cuda_library_entry, cuLibraryLoadFromFile, library, fileName,
                                  jitOptions, jitOptionsValues, numJitOptions,
                                  libraryOptions, libraryOptionValues, numLibraryOptions);
    }
    module_load_scope_t scope = {0};
    CUresult res;
    pthread_cleanup_push(module_load_scope_cleanup, &scope);
    begin_module_load(&scope);
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuLibraryLoadFromFile, library, fileName,
                             jitOptions, jitOptionsValues, numJitOptions,
                             libraryOptions, libraryOptionValues, numLibraryOptions);
    res = finish_library_load(&scope, library, res);
    pthread_cleanup_pop(1);
    return res;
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
    if (res == CUDA_SUCCESS && pKernel != NULL) {
        module_kernel_register(*pKernel, library);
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
            module_kernel_register(kernels[i], lib);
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
    /* Sampling reads the current context's device, so make the launch
     * context current while this use is accounted. */
    CUcontext cur;
    if (!current_context(&cur) || cur != ctx) {
        if (CUDA_FIND_ENTRY(cuda_library_entry, cuCtxPushCurrent_v2) == NULL ||
            CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxPushCurrent_v2, ctx) != CUDA_SUCCESS) {
            LOG_WARN("cannot make the launch context current, skipping kernel accounting");
            return call(arg);
        }
        scope.ctx_pushed = 1;
    }
    pthread_cleanup_push(module_load_scope_cleanup, &scope);
    begin_module_load(&scope);
    /* Another thread may have used it while this one waited for the lock. */
    if (scope.ctx == NULL || scope.kernel_used || scope.library == NULL) {
        module_load_scope_cleanup(&scope);
        res = call(arg);
    } else {
        res = call(arg);
        if (res == CUDA_SUCCESS) {
            module_kernel_mark_used(kernel, scope.ctx);
        }
        res = finish_code_load(&scope, (void *)scope.library, res, NULL);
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
