#include <errno.h>
#include <link.h>
#include <fcntl.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include "include/nvml_prefix.h"
#include <nvml.h>
#include "include/log_utils.h"
#include "include/libcuda_hook.h"
#include "include/libvgpu.h"
#include "include/real_dlsym.h"
#include "include/utils.h"
#include "include/nvml_override.h"
#include "include/hostpid_broker.h"
#include "include/hostpid_fallback_lock.h"
#include "allocator/allocator.h"
#include "multiprocess/multiprocess_memory_limit.h"

extern void init_utilization_watcher(void);
extern int set_host_pid(int hostpid);
extern void allocator_init(void);
static void preInit(void);
static int is_cuda_hook(const char *symbol);
void childReinitPostInit();

static __thread int in_preinit;
pthread_once_t pre_cuinit_flag = PTHREAD_ONCE_INIT;
pthread_once_t post_cuinit_flag = PTHREAD_ONCE_INIT;
pthread_once_t hostpid_flag = PTHREAD_ONCE_INIT;

/* pidfound is to enable core utilization, if we don't find hostpid in container, then we have no
 where to find its core utilization */
extern int pidfound;

/* used to switch on/off the core utilization limitation*/
extern int env_utilization_switch;

/* context size for a certain task, we need to add it into device-memory usage*/
extern size_t context_size;

/* This is the symbol search function */
fp_dlsym real_dlsym = NULL;

/* Set while HAMi calls a driver's init. On WSL2, libcuda.so.1 and
 * libnvidia-ml.so.1 are loaders: during init they open the real driver and
 * look its entry points up with dlsym on that handle. Handing them HAMi's
 * hooks made init call itself until the stack overflowed, so lookups through
 * another library's handle get the real symbols then. A lookup through
 * RTLD_DEFAULT or the hooked library's own handle, such as a plugin caching a
 * function while init runs, still gets the hook, or it would bypass the
 * limit for good. */
static __thread int driver_init_depth;
static void *hooked_driver_handles[2];

void driver_init_enter(void) { driver_init_depth++; }
void driver_init_leave(void) { driver_init_depth--; }

void driver_library_opened(void *handle) {
    if (handle == NULL) return;
    for (size_t i = 0; i < sizeof(hooked_driver_handles) / sizeof(hooked_driver_handles[0]); i++) {
        void *expected = NULL;
        if (__atomic_load_n(&hooked_driver_handles[i], __ATOMIC_ACQUIRE) == handle ||
            __atomic_compare_exchange_n(&hooked_driver_handles[i], &expected, handle, 0,
                                        __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
            return;
    }
}

/* A lookup a driver's loader makes in the library it opened during init. */
static int driver_loader_lookup(void *handle) {
    if (driver_init_depth == 0 || handle == RTLD_DEFAULT || handle == RTLD_NEXT) return 0;
    for (size_t i = 0; i < sizeof(hooked_driver_handles) / sizeof(hooked_driver_handles[0]); i++) {
        if (__atomic_load_n(&hooked_driver_handles[i], __ATOMIC_ACQUIRE) == handle) return 0;
    }
    return 1;
}

static void initialize_dlsym(void) {
    if (!__atomic_load_n(&real_dlsym, __ATOMIC_ACQUIRE)) {
        fp_dlsym found = hami_find_real_dlsym(), expected = NULL;
        if (found)
            __atomic_compare_exchange_n(&real_dlsym, &expected, found, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
        else
            LOG_ERROR("real dlsym not found");
    }
}

/* Called by dlsym_entry.S before its caller-preserving RTLD_NEXT tail jump. */
__attribute__((visibility("hidden")))
fp_dlsym libvgpu_get_real_dlsym(void) {
    initialize_dlsym();
    return real_dlsym;
}

/* Never hold the publication once while entering the dynamic loader. A
 * plugin constructor may already hold the loader lock when another caller
 * starts loading CUDA. Each contender resolves privately, then exactly one
 * publishes its complete table. RTLD_NODELETE keeps the addresses valid.
 * A contender without cuInit found no driver and never publishes. Once no
 * other one is loading, the process is settled as having no driver, so that
 * later lookups do not load again. A contender that was not counted yet can
 * still publish after that, so settling must not use up the publication. */
static __thread void **pending_dispatch;
static int dispatch_ready;

/* cuInit goes last: cuda_driver_loaded() then means the table is complete. */
static void publish_dispatch(void) {
    for (int i = CUDA_ENTRY_END - 1; i >= 0; --i)
        __atomic_store_n(&cuda_library_entry[i].fn_ptr, pending_dispatch[i], __ATOMIC_RELEASE);
}

static int ensure_dispatch(void) {
    static pthread_once_t logging = PTHREAD_ONCE_INIT;
    static pthread_once_t published = PTHREAD_ONCE_INIT;
    static int loading;
    if (in_preinit) return 0;
    if (__atomic_load_n(&dispatch_ready, __ATOMIC_ACQUIRE)) return 1;

    in_preinit = 1;
    pthread_once(&logging, log_utils_init);
    initialize_dlsym();
    void *entries[CUDA_ENTRY_END] = {0};
    __atomic_add_fetch(&loading, 1, __ATOMIC_ACQ_REL);
    resolve_cuda_libraries(entries);
    pthread_once(&pre_cuinit_flag, preInit);
    if (entries[CUDA_OVERRIDE_ENUM(cuInit)] != NULL) {
        pending_dispatch = entries;
        pthread_once(&published, publish_dispatch);
        pending_dispatch = NULL;
        __atomic_store_n(&dispatch_ready, 1, __ATOMIC_RELEASE);
    } else if (__atomic_sub_fetch(&loading, 1, __ATOMIC_ACQ_REL) == 0) {
        __atomic_store_n(&dispatch_ready, 1, __ATOMIC_RELEASE);
    }
    in_preinit = 0;
    return __atomic_load_n(&dispatch_ready, __ATOMIC_ACQUIRE);
}

/* During its constructor libcuda has not yet returned from dlopen, so its
 * handle isn't registered. Only trust a lookup from that loader into a
 * separate object that itself exports the requested resolver. */
static int private_resolver(void *caller, void *handle, void *native) {
    Dl_info info;
    struct link_map *from, *target, *provider, *loader;
    if (!dladdr1(caller, &info, (void **)&from, RTLD_DL_LINKMAP) ||
        !dladdr1(native, &info, (void **)&provider, RTLD_DL_LINKMAP) ||
        dlinfo(handle, RTLD_DI_LINKMAP, &target) != 0 || provider != target || from == target)
        return 0;
    void *driver = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
    if (!driver) return 0;
    int internal = dlinfo(driver, RTLD_DI_LINKMAP, &loader) == 0 && loader == from;
    dlclose(driver);
    return internal;
}

/* RTLD_NEXT is handled in dlsym_entry.S on supported architectures. */
__attribute__((visibility("hidden")))
void* libvgpu_dlsym_dispatch(void* handle, const char* symbol) {
    LOG_DEBUG("into dlsym %s", symbol);
    initialize_dlsym();
    if (real_dlsym == NULL) {
        return NULL;
    }
    if (driver_loader_lookup(handle)) {
        return real_dlsym(handle, symbol);
    }
    if (symbol[0] == 'c' && symbol[1] == 'u') {
        int legacy = strcmp(symbol, "cuGetProcAddress") == 0;
        int resolver = legacy || strcmp(symbol, "cuGetProcAddress_v2") == 0;
        int init = strcmp(symbol, "cuInit") == 0;
        /* Keep the CUDA 12.8+ export-table exception. Never inspect an
         * unfinished table or let a cached public pointer bypass HAMi. */
        if (strcmp(symbol, "cuGetExportTable") != 0 && !ensure_dispatch()) {
            if (!resolver && !init)
                return is_cuda_hook(symbol) ? NULL : real_dlsym(handle, symbol);
            if (handle != RTLD_DEFAULT) {
                void *native = real_dlsym(handle, symbol);
                if (!native) return NULL;
                if (resolver && in_preinit && private_resolver(__builtin_return_address(0), handle, native))
                    return native;
            }
            if (init) return (void *)cuInit;
            return legacy ? (void *)cuGetProcAddress : (void *)cuGetProcAddress_v2;
        }
        /* Look the hook up in the table rather than with dlsym on this
         * library, which only sees exported symbols and so finds nothing
         * when the library is built with -fvisibility=hidden. */
        void *f = __dlsym_hook_section_exported(symbol);
        if (f!=NULL)
            return f;
    }
    #ifdef HOOK_NVML_ENABLE
    if (symbol[0] == 'n' && symbol[1] == 'v' &&
          symbol[2] == 'm' && symbol[3] == 'l' ) {
        void* f = __dlsym_hook_section_nvml(handle, symbol);
        if (f != NULL) {
            return f;
        }
    }
#endif
    return real_dlsym(handle, symbol);
}

#if !defined(__x86_64__) && !defined(__aarch64__)
/* Preserve the existing fallback on architectures without an assembly entry. */
FUNC_ATTR_VISIBLE void* dlsym(void* handle, const char* symbol) {
    if (handle == RTLD_NEXT) {
        fp_dlsym next_dlsym = libvgpu_get_real_dlsym();
        return next_dlsym == NULL ? NULL : next_dlsym(handle, symbol);
    }
    return libvgpu_dlsym_dispatch(handle, symbol);
}
#endif

struct cuda_hook {
    const char *name;
    void *table_function;
    void *exported_function;
    const cuda_entry_t *driver;
};

enum { CUDA_HOOK_CAPACITY = 2048 };
_Static_assert(2 * CUDA_ENTRY_END < CUDA_HOOK_CAPACITY, "CUDA hook index needs an empty slot");
static struct cuda_hook cuda_hooks[CUDA_HOOK_CAPACITY];

static struct cuda_hook *cuda_hook_slot(const char *name) {
    for (uint32_t hash = cuda_symbol_hash(name, strlen(name));; ++hash) {
        struct cuda_hook *slot = &cuda_hooks[hash % CUDA_HOOK_CAPACITY];
        if (!slot->name || strcmp(slot->name, name) == 0)
            return slot;
    }
}

static void register_cuda_hook(const char *written, const char *exported, void *function) {
    struct cuda_hook *table_slot = cuda_hook_slot(written);
    table_slot->name = written;
    table_slot->table_function = function;
    struct cuda_hook *export_slot = cuda_hook_slot(exported);
    export_slot->name = exported;
    export_slot->exported_function = function;
}

#define CUDA_EXPORTED_NAME(function) #function
#define DLSYM_HOOK_FUNC(function) register_cuda_hook(#function, CUDA_EXPORTED_NAME(function), (void *)function)

static void build_cuda_hook_index(void) {
    DLSYM_HOOK_FUNC(cuStreamSynchronize_ptsz);
    DLSYM_HOOK_FUNC(cuMemcpyAsync_ptsz);
    DLSYM_HOOK_FUNC(cuMemAllocAsync_ptsz);
    DLSYM_HOOK_FUNC(cuMemFreeAsync_ptsz);
    DLSYM_HOOK_FUNC(cuMemAllocFromPoolAsync_ptsz);
    DLSYM_HOOK_FUNC(cuGraphInstantiateWithParams_ptsz);
    DLSYM_HOOK_FUNC(cuGraphUpload_ptsz);
    DLSYM_HOOK_FUNC(cuGraphLaunch_ptsz);
    DLSYM_HOOK_FUNC(cuStreamBeginCapture_v2_ptsz);
    DLSYM_HOOK_FUNC(cuStreamEndCapture_ptsz);
    for (size_t index = 0; index < CUDA_ENTRY_END; ++index) {
        const cuda_entry_t *driver = &cuda_library_entry[index];
        struct cuda_hook *slot = cuda_hook_slot(driver->name);
        if (!slot->name) {
            slot->name = driver->name;
            slot->driver = driver;
        }
    }
    DLSYM_HOOK_FUNC(cuInit);
    DLSYM_HOOK_FUNC(cuGetProcAddress);
    DLSYM_HOOK_FUNC(cuGetProcAddress_v2);
    //Context
    DLSYM_HOOK_FUNC(cuCtxCreate_v2);
    DLSYM_HOOK_FUNC(cuCtxCreate_v3);
    DLSYM_HOOK_FUNC(cuCtxCreate_v4);
#if CUDA_VERSION >= 12040
    DLSYM_HOOK_FUNC(cuGreenCtxCreate);
    DLSYM_HOOK_FUNC(cuGreenCtxDestroy);
#endif
    DLSYM_HOOK_FUNC(cuDevicePrimaryCtxGetState);
    DLSYM_HOOK_FUNC(cuDevicePrimaryCtxRetain);
    DLSYM_HOOK_FUNC(cuDevicePrimaryCtxSetFlags_v2);
    DLSYM_HOOK_FUNC(cuDevicePrimaryCtxRelease_v2);
    DLSYM_HOOK_FUNC(cuDevicePrimaryCtxReset_v2);
    DLSYM_HOOK_FUNC(cuDriverGetVersion);
    DLSYM_HOOK_FUNC(cuDeviceGetTexture1DLinearMaxWidth);
    DLSYM_HOOK_FUNC(cuDeviceSetMemPool);
    DLSYM_HOOK_FUNC(cuFlushGPUDirectRDMAWrites);
    DLSYM_HOOK_FUNC(cuCtxDestroy_v2);
    DLSYM_HOOK_FUNC(cuCtxAttach);
    DLSYM_HOOK_FUNC(cuCtxDetach);
    DLSYM_HOOK_FUNC(cuCtxGetApiVersion);
    DLSYM_HOOK_FUNC(cuCtxGetCacheConfig);
    DLSYM_HOOK_FUNC(cuCtxGetCurrent);
    DLSYM_HOOK_FUNC(cuCtxGetFlags);
    DLSYM_HOOK_FUNC(cuCtxGetLimit);
    DLSYM_HOOK_FUNC(cuCtxGetSharedMemConfig);
    DLSYM_HOOK_FUNC(cuCtxGetStreamPriorityRange);
    DLSYM_HOOK_FUNC(cuCtxPopCurrent_v2);
    DLSYM_HOOK_FUNC(cuCtxPushCurrent_v2);
    DLSYM_HOOK_FUNC(cuCtxSetCacheConfig);
    DLSYM_HOOK_FUNC(cuCtxSetCurrent);
    DLSYM_HOOK_FUNC(cuCtxSetLimit);
    DLSYM_HOOK_FUNC(cuCtxSetSharedMemConfig);
    DLSYM_HOOK_FUNC(cuCtxSynchronize);
    DLSYM_HOOK_FUNC(cuCtxSynchronize_v2);
    DLSYM_HOOK_FUNC(cuArray3DCreate_v2);
    DLSYM_HOOK_FUNC(cuArrayCreate_v2);
    DLSYM_HOOK_FUNC(cuArrayDestroy);
    DLSYM_HOOK_FUNC(cuMemAlloc_v2);
    DLSYM_HOOK_FUNC(cuMemAllocHost_v2);
    DLSYM_HOOK_FUNC(cuMemAllocManaged);
    DLSYM_HOOK_FUNC(cuMemAllocPitch_v2);
    DLSYM_HOOK_FUNC(cuMemFree_v2);
    DLSYM_HOOK_FUNC(cuMemFreeHost);
    DLSYM_HOOK_FUNC(cuMemHostAlloc);
    DLSYM_HOOK_FUNC(cuMemHostRegister_v2);
    DLSYM_HOOK_FUNC(cuMemHostUnregister);
    DLSYM_HOOK_FUNC(cuMipmappedArrayCreate);
    DLSYM_HOOK_FUNC(cuMipmappedArrayDestroy);
    DLSYM_HOOK_FUNC(cuStreamCreate);
    DLSYM_HOOK_FUNC(cuStreamDestroy_v2);
    DLSYM_HOOK_FUNC(cuStreamSynchronize);
    DLSYM_HOOK_FUNC(cuDeviceGet);
    DLSYM_HOOK_FUNC(cuCtxGetDevice);
    DLSYM_HOOK_FUNC(cuCtxGetDevice_v2);
    DLSYM_HOOK_FUNC(cuDeviceGetAttribute);
    DLSYM_HOOK_FUNC(cuDeviceGetCount);
    DLSYM_HOOK_FUNC(cuDeviceGetName);
    DLSYM_HOOK_FUNC(cuDeviceCanAccessPeer);
    DLSYM_HOOK_FUNC(cuDeviceGetP2PAttribute);
    DLSYM_HOOK_FUNC(cuDeviceGetByPCIBusId);
    DLSYM_HOOK_FUNC(cuDeviceGetPCIBusId);
    DLSYM_HOOK_FUNC(cuDeviceGetDefaultMemPool);
    DLSYM_HOOK_FUNC(cuDeviceGetLuid);
    DLSYM_HOOK_FUNC(cuDeviceGetUuid);
    DLSYM_HOOK_FUNC(cuDeviceGetUuid_v2);
    DLSYM_HOOK_FUNC(cuDeviceGetMemPool);
    DLSYM_HOOK_FUNC(cuDeviceTotalMem_v2);
    DLSYM_HOOK_FUNC(cuPointerGetAttributes);
    DLSYM_HOOK_FUNC(cuPointerGetAttribute);
    DLSYM_HOOK_FUNC(cuPointerSetAttribute);
    DLSYM_HOOK_FUNC(cuFuncSetCacheConfig);
    DLSYM_HOOK_FUNC(cuFuncSetSharedMemConfig);
    DLSYM_HOOK_FUNC(cuFuncGetAttribute);
    DLSYM_HOOK_FUNC(cuFuncSetAttribute);
    DLSYM_HOOK_FUNC(cuLaunchKernel);
    DLSYM_HOOK_FUNC(cuLaunchKernelEx);
    DLSYM_HOOK_FUNC(cuLaunchCooperativeKernel);
    DLSYM_HOOK_FUNC(cuIpcOpenMemHandle_v2);
    DLSYM_HOOK_FUNC(cuIpcGetMemHandle);
    DLSYM_HOOK_FUNC(cuIpcCloseMemHandle);
    DLSYM_HOOK_FUNC(cuMemGetAddressRange_v2);
    DLSYM_HOOK_FUNC(cuMemcpy);
    DLSYM_HOOK_FUNC(cuMemcpyPeer);
    DLSYM_HOOK_FUNC(cuMemcpyPeerAsync);
    DLSYM_HOOK_FUNC(cuMemcpyAsync);
    DLSYM_HOOK_FUNC(cuMemcpyHtoDAsync_v2_ptsz);
    DLSYM_HOOK_FUNC(cuMemcpyDtoHAsync_v2_ptsz);
    DLSYM_HOOK_FUNC(cuMemcpyDtoDAsync_v2_ptsz);
    DLSYM_HOOK_FUNC(cuMemsetD8Async_ptsz);
    DLSYM_HOOK_FUNC(cuMemsetD2D8Async_ptsz);
    DLSYM_HOOK_FUNC(cuMemsetD16Async_ptsz);
    DLSYM_HOOK_FUNC(cuMemsetD2D16Async_ptsz);
    DLSYM_HOOK_FUNC(cuMemsetD32Async_ptsz);
    DLSYM_HOOK_FUNC(cuMemsetD2D32Async_ptsz);
    DLSYM_HOOK_FUNC(cuLaunchKernel_ptsz);
    DLSYM_HOOK_FUNC(cuMemcpy2DAsync_v2_ptsz);
    DLSYM_HOOK_FUNC(cuMemcpy3DAsync_v2_ptsz);
    DLSYM_HOOK_FUNC(cuMemcpy3DPeerAsync_ptsz);
    DLSYM_HOOK_FUNC(cuMemcpyPeerAsync_ptsz);
    DLSYM_HOOK_FUNC(cuMemPrefetchAsync_ptsz);
    DLSYM_HOOK_FUNC(cuMemPrefetchAsync_v2_ptsz);
    DLSYM_HOOK_FUNC(cuLaunchCooperativeKernel_ptsz);
    DLSYM_HOOK_FUNC(cuMemcpy_ptds);
    DLSYM_HOOK_FUNC(cuMemcpyHtoD_v2_ptds);
    DLSYM_HOOK_FUNC(cuMemcpyDtoH_v2_ptds);
    DLSYM_HOOK_FUNC(cuMemcpyDtoD_v2_ptds);
    DLSYM_HOOK_FUNC(cuMemcpyAtoD_v2_ptds);
    DLSYM_HOOK_FUNC(cuMemcpyDtoA_v2_ptds);
    DLSYM_HOOK_FUNC(cuMemcpyPeer_ptds);
    DLSYM_HOOK_FUNC(cuMemcpy2D_v2_ptds);
    DLSYM_HOOK_FUNC(cuMemcpy2DUnaligned_v2_ptds);
    DLSYM_HOOK_FUNC(cuMemcpy3D_v2_ptds);
    DLSYM_HOOK_FUNC(cuMemcpy3DPeer_ptds);
    DLSYM_HOOK_FUNC(cuMemsetD8_v2_ptds);
    DLSYM_HOOK_FUNC(cuMemsetD2D8_v2_ptds);
    DLSYM_HOOK_FUNC(cuMemsetD16_v2_ptds);
    DLSYM_HOOK_FUNC(cuMemsetD2D16_v2_ptds);
    DLSYM_HOOK_FUNC(cuMemsetD32_v2_ptds);
    DLSYM_HOOK_FUNC(cuMemsetD2D32_v2_ptds);
    DLSYM_HOOK_FUNC(cuLaunchKernelEx_ptsz);
    DLSYM_HOOK_FUNC(cuMemcpyAtoD_v2);
    DLSYM_HOOK_FUNC(cuMemcpyDtoA_v2);
    DLSYM_HOOK_FUNC(cuMemcpyDtoD_v2);
    DLSYM_HOOK_FUNC(cuMemcpyDtoDAsync_v2);
    DLSYM_HOOK_FUNC(cuMemcpyDtoH_v2);
    DLSYM_HOOK_FUNC(cuMemcpyDtoHAsync_v2);
    DLSYM_HOOK_FUNC(cuMemcpyHtoD_v2);
    DLSYM_HOOK_FUNC(cuMemcpyHtoDAsync_v2);
    DLSYM_HOOK_FUNC(cuMemsetD16_v2);
    DLSYM_HOOK_FUNC(cuMemsetD16Async);
    DLSYM_HOOK_FUNC(cuMemsetD2D16_v2);
    DLSYM_HOOK_FUNC(cuMemsetD2D16Async);
    DLSYM_HOOK_FUNC(cuMemsetD2D32_v2);
    DLSYM_HOOK_FUNC(cuMemsetD2D32Async);
    DLSYM_HOOK_FUNC(cuMemsetD2D8_v2);
    DLSYM_HOOK_FUNC(cuMemsetD2D8Async);
    DLSYM_HOOK_FUNC(cuMemsetD32_v2);
    DLSYM_HOOK_FUNC(cuMemsetD32Async);
    DLSYM_HOOK_FUNC(cuMemsetD8_v2);
    DLSYM_HOOK_FUNC(cuMemsetD8Async);
    /* memory.c compiles this one only below 13.0; match it. */
#if CUDA_VERSION < 13000
    DLSYM_HOOK_FUNC(cuMemAdvise);
#endif
    DLSYM_HOOK_FUNC(cuMemAdvise_v2);
    DLSYM_HOOK_FUNC(cuEventCreate);
    DLSYM_HOOK_FUNC(cuEventDestroy_v2);
    DLSYM_HOOK_FUNC(cuModuleLoad);
    DLSYM_HOOK_FUNC(cuModuleLoadData);
    DLSYM_HOOK_FUNC(cuModuleLoadDataEx);
    DLSYM_HOOK_FUNC(cuModuleLoadFatBinary);
    DLSYM_HOOK_FUNC(cuModuleGetFunction);
    DLSYM_HOOK_FUNC(cuModuleUnload);
    DLSYM_HOOK_FUNC(cuModuleGetGlobal_v2);
    DLSYM_HOOK_FUNC(cuModuleGetTexRef);
    DLSYM_HOOK_FUNC(cuModuleGetSurfRef);
#if CUDA_VERSION >= 12000
    DLSYM_HOOK_FUNC(cuLibraryLoadData);
    DLSYM_HOOK_FUNC(cuLibraryLoadFromFile);
    DLSYM_HOOK_FUNC(cuLibraryUnload);
    DLSYM_HOOK_FUNC(cuLibraryGetKernel);
    DLSYM_HOOK_FUNC(cuLibraryGetGlobal);
#if CUDA_VERSION >= 12040
    DLSYM_HOOK_FUNC(cuLibraryEnumerateKernels);
#endif
    DLSYM_HOOK_FUNC(cuKernelGetFunction);
#endif
    DLSYM_HOOK_FUNC(cuLinkAddData_v2);
    DLSYM_HOOK_FUNC(cuLinkCreate_v2);
    DLSYM_HOOK_FUNC(cuLinkAddFile_v2);
    DLSYM_HOOK_FUNC(cuLinkComplete);
    DLSYM_HOOK_FUNC(cuLinkDestroy);
    DLSYM_HOOK_FUNC(cuMemAddressReserve);
    DLSYM_HOOK_FUNC(cuMemCreate);
    DLSYM_HOOK_FUNC(cuMemRelease);
    DLSYM_HOOK_FUNC(cuMemMap);
    DLSYM_HOOK_FUNC(cuStreamBeginCapture);
    DLSYM_HOOK_FUNC(cuStreamBeginCapture_ptsz);
    DLSYM_HOOK_FUNC(cuStreamBeginCapture_v2);
    DLSYM_HOOK_FUNC(cuStreamEndCapture);
    DLSYM_HOOK_FUNC(cuMemUnmap);
    DLSYM_HOOK_FUNC(cuMemRetainAllocationHandle);
    DLSYM_HOOK_FUNC(cuMemExportToShareableHandle);
    DLSYM_HOOK_FUNC(cuMemImportFromShareableHandle);
    DLSYM_HOOK_FUNC(cuMemAllocAsync);
    DLSYM_HOOK_FUNC(cuMemFreeAsync);
    DLSYM_HOOK_FUNC(cuGraphAddMemAllocNode);
    DLSYM_HOOK_FUNC(cuGraphAddNode);
    DLSYM_HOOK_FUNC(cuGraphAddNode_v2);
    DLSYM_HOOK_FUNC(cuGraphAddNode_v3);
    DLSYM_HOOK_FUNC(cuGraphAddMemFreeNode);
    // memory ops
    DLSYM_HOOK_FUNC(cuMemHostGetDevicePointer_v2);
    DLSYM_HOOK_FUNC(cuMemHostGetFlags);
    DLSYM_HOOK_FUNC(cuMemPoolTrimTo);
    DLSYM_HOOK_FUNC(cuMemPoolSetAttribute);
    DLSYM_HOOK_FUNC(cuMemPoolGetAttribute);
    DLSYM_HOOK_FUNC(cuMemPoolSetAccess);
    DLSYM_HOOK_FUNC(cuMemPoolGetAccess);
    DLSYM_HOOK_FUNC(cuMemPoolCreate);
    DLSYM_HOOK_FUNC(cuMemPoolDestroy);
    DLSYM_HOOK_FUNC(cuMemAllocFromPoolAsync);
    DLSYM_HOOK_FUNC(cuMemPoolExportToShareableHandle);
    DLSYM_HOOK_FUNC(cuMemPoolImportFromShareableHandle);
    DLSYM_HOOK_FUNC(cuMemPoolExportPointer);
    DLSYM_HOOK_FUNC(cuMemPoolImportPointer);
    DLSYM_HOOK_FUNC(cuMemcpy2DUnaligned_v2);
    DLSYM_HOOK_FUNC(cuMemcpy2D_v2);
    DLSYM_HOOK_FUNC(cuMemcpy2DAsync_v2);
    DLSYM_HOOK_FUNC(cuMemcpy3D_v2);
    DLSYM_HOOK_FUNC(cuMemcpy3DAsync_v2);
    DLSYM_HOOK_FUNC(cuMemcpy3DPeer);
    DLSYM_HOOK_FUNC(cuMemcpy3DPeerAsync);
    /* Same as cuMemAdvise above. */
#if CUDA_VERSION < 13000
    DLSYM_HOOK_FUNC(cuMemPrefetchAsync);
#endif
    DLSYM_HOOK_FUNC(cuMemPrefetchAsync_v2);
    DLSYM_HOOK_FUNC(cuMemRangeGetAttribute);
    DLSYM_HOOK_FUNC(cuMemRangeGetAttributes);
    // external resource interoperability
    DLSYM_HOOK_FUNC(cuImportExternalMemory);
    DLSYM_HOOK_FUNC(cuExternalMemoryGetMappedBuffer);
    DLSYM_HOOK_FUNC(cuExternalMemoryGetMappedMipmappedArray);
    DLSYM_HOOK_FUNC(cuDestroyExternalMemory);
    DLSYM_HOOK_FUNC(cuImportExternalSemaphore);
    DLSYM_HOOK_FUNC(cuSignalExternalSemaphoresAsync);
    DLSYM_HOOK_FUNC(cuWaitExternalSemaphoresAsync);
    DLSYM_HOOK_FUNC(cuDestroyExternalSemaphore);
    // cuda Graph 
    DLSYM_HOOK_FUNC(cuGraphCreate);
    DLSYM_HOOK_FUNC(cuGraphAddKernelNode_v2);
    DLSYM_HOOK_FUNC(cuGraphKernelNodeGetParams_v2);
    DLSYM_HOOK_FUNC(cuGraphKernelNodeSetParams_v2);
    DLSYM_HOOK_FUNC(cuGraphAddMemcpyNode);
    DLSYM_HOOK_FUNC(cuGraphMemcpyNodeGetParams);
    DLSYM_HOOK_FUNC(cuGraphMemcpyNodeSetParams);
    DLSYM_HOOK_FUNC(cuGraphAddMemsetNode);
    DLSYM_HOOK_FUNC(cuGraphMemsetNodeGetParams);
    DLSYM_HOOK_FUNC(cuGraphMemsetNodeSetParams);
    DLSYM_HOOK_FUNC(cuGraphAddHostNode);
    DLSYM_HOOK_FUNC(cuGraphHostNodeGetParams);
    DLSYM_HOOK_FUNC(cuGraphHostNodeSetParams);
    DLSYM_HOOK_FUNC(cuGraphAddChildGraphNode);
    DLSYM_HOOK_FUNC(cuGraphChildGraphNodeGetGraph);
    DLSYM_HOOK_FUNC(cuGraphAddEmptyNode);
    DLSYM_HOOK_FUNC(cuGraphAddEventRecordNode);
    DLSYM_HOOK_FUNC(cuGraphEventRecordNodeGetEvent);
    DLSYM_HOOK_FUNC(cuGraphEventRecordNodeSetEvent);
    DLSYM_HOOK_FUNC(cuGraphAddEventWaitNode);
    DLSYM_HOOK_FUNC(cuGraphEventWaitNodeGetEvent);
    DLSYM_HOOK_FUNC(cuGraphEventWaitNodeSetEvent);
    DLSYM_HOOK_FUNC(cuGraphAddExternalSemaphoresSignalNode);
    DLSYM_HOOK_FUNC(cuGraphExternalSemaphoresSignalNodeGetParams);
    DLSYM_HOOK_FUNC(cuGraphExternalSemaphoresSignalNodeSetParams);
    DLSYM_HOOK_FUNC(cuGraphAddExternalSemaphoresWaitNode);
    DLSYM_HOOK_FUNC(cuGraphExternalSemaphoresWaitNodeGetParams);
    DLSYM_HOOK_FUNC(cuGraphExternalSemaphoresWaitNodeSetParams);
    DLSYM_HOOK_FUNC(cuGraphExecExternalSemaphoresSignalNodeSetParams);
    DLSYM_HOOK_FUNC(cuGraphExecExternalSemaphoresWaitNodeSetParams);
    DLSYM_HOOK_FUNC(cuGraphClone);
    DLSYM_HOOK_FUNC(cuGraphNodeFindInClone);
    DLSYM_HOOK_FUNC(cuGraphNodeGetType);
    DLSYM_HOOK_FUNC(cuGraphGetNodes);
    DLSYM_HOOK_FUNC(cuGraphGetRootNodes);
    DLSYM_HOOK_FUNC(cuGraphGetEdges);
    DLSYM_HOOK_FUNC(cuGraphGetEdges_v2);
    DLSYM_HOOK_FUNC(cuGraphNodeGetDependencies);
    DLSYM_HOOK_FUNC(cuGraphNodeGetDependencies_v2);
    DLSYM_HOOK_FUNC(cuGraphNodeGetDependentNodes);
    DLSYM_HOOK_FUNC(cuGraphNodeGetDependentNodes_v2);
    DLSYM_HOOK_FUNC(cuGraphAddDependencies);
    DLSYM_HOOK_FUNC(cuGraphAddDependencies_v2);
    DLSYM_HOOK_FUNC(cuGraphRemoveDependencies);
    DLSYM_HOOK_FUNC(cuGraphRemoveDependencies_v2);
    DLSYM_HOOK_FUNC(cuGraphDestroyNode);
    DLSYM_HOOK_FUNC(cuGraphInstantiate);
    DLSYM_HOOK_FUNC(cuGraphInstantiateWithFlags);
    DLSYM_HOOK_FUNC(cuGraphInstantiateWithParams);
    DLSYM_HOOK_FUNC(cuGraphUpload);
    DLSYM_HOOK_FUNC(cuGraphLaunch);
    DLSYM_HOOK_FUNC(cuGraphExecDestroy);
    DLSYM_HOOK_FUNC(cuGraphExecUpdate_v2);
    DLSYM_HOOK_FUNC(cuGraphExecUpdate);
    DLSYM_HOOK_FUNC(cuGraphExecKernelNodeSetParams_v2);
    DLSYM_HOOK_FUNC(cuGraphExecKernelNodeSetParams);
    DLSYM_HOOK_FUNC(cuGraphExecNodeSetParams);
    DLSYM_HOOK_FUNC(cuGraphExecChildGraphNodeSetParams);
    DLSYM_HOOK_FUNC(cuGraphDestroy);
    DLSYM_HOOK_FUNC(cuDeviceGraphMemTrim);
#ifdef HOOK_MEMINFO_ENABLE
    DLSYM_HOOK_FUNC(cuMemGetInfo_v2);
#endif
}

#undef DLSYM_HOOK_FUNC
#undef CUDA_EXPORTED_NAME

static void *matched_hook(const char *symbol, void *function) {
#ifdef DLSYM_HOOK_DEBUG
    if (function)
        LOG_DEBUG("Detect dlsym for %s", symbol);
#endif
    return function;
}

static const struct cuda_hook *lookup_cuda_hook(const char *symbol) {
    static pthread_once_t initialized = PTHREAD_ONCE_INIT;
    pthread_once(&initialized, build_cuda_hook_index);
    return cuda_hook_slot(symbol);
}

static int is_cuda_hook(const char *symbol) {
    return lookup_cuda_hook(symbol)->name != NULL;
}

/* Match table names; used by cuGetProcAddress, which resolves versions first. */
void* __dlsym_hook_section(void* handle, const char* symbol) {
    (void)handle;
    const struct cuda_hook *hook = lookup_cuda_hook(symbol);
    if (hook->driver && !hook->driver->fn_ptr) {
        LOG_WARN("CUDA driver does not provide %s", symbol);
        return NULL;
    }
    return matched_hook(symbol, hook->table_function);
}

/* Match exported names; used by the dlsym hook. */
void* __dlsym_hook_section_exported(const char* symbol) {
    const struct cuda_hook *hook = lookup_cuda_hook(symbol);
    if (hook->driver && !hook->driver->fn_ptr)
        return NULL;
    return matched_hook(symbol, hook->exported_function);
}

#define DLSYM_HOOK_FUNC(function) \
    if (strcmp(symbol, #function) == 0) return matched_hook(symbol, (void *)function)

void* __dlsym_hook_section_nvml(void* handle, const char* symbol) {
    DLSYM_HOOK_FUNC(nvmlInit);
    /** nvmlShutdown */
    DLSYM_HOOK_FUNC(nvmlShutdown);
    /** nvmlErrorString */
    DLSYM_HOOK_FUNC(nvmlErrorString);
    /** nvmlDeviceGetHandleByIndex */
    DLSYM_HOOK_FUNC(nvmlDeviceGetHandleByIndex);
    /** nvmlDeviceGetComputeRunningProcesses */
    DLSYM_HOOK_FUNC(nvmlDeviceGetComputeRunningProcesses);
    /** nvmlDeviceGetPciInfo */
    DLSYM_HOOK_FUNC(nvmlDeviceGetPciInfo);
    /** nvmlDeviceGetProcessUtilization */
    DLSYM_HOOK_FUNC(nvmlDeviceGetProcessUtilization);
    /** nvmlDeviceGetProcessesUtilizationInfo */
    DLSYM_HOOK_FUNC(nvmlDeviceGetProcessesUtilizationInfo);
    /** nvmlDeviceGetCount */
    DLSYM_HOOK_FUNC(nvmlDeviceGetCount);
    /** nvmlDeviceClearAccountingPids */
    DLSYM_HOOK_FUNC(nvmlDeviceClearAccountingPids);
    /** nvmlDeviceClearCpuAffinity */
    DLSYM_HOOK_FUNC(nvmlDeviceClearCpuAffinity);
    /** nvmlDeviceClearEccErrorCounts */
    DLSYM_HOOK_FUNC(nvmlDeviceClearEccErrorCounts);
    /** nvmlDeviceDiscoverGpus */
    DLSYM_HOOK_FUNC(nvmlDeviceDiscoverGpus);
    /** nvmlDeviceFreezeNvLinkUtilizationCounter */
    DLSYM_HOOK_FUNC(nvmlDeviceFreezeNvLinkUtilizationCounter);
    /** nvmlDeviceGetAccountingBufferSize */
    DLSYM_HOOK_FUNC(nvmlDeviceGetAccountingBufferSize);
    /** nvmlDeviceGetAccountingMode */
    DLSYM_HOOK_FUNC(nvmlDeviceGetAccountingMode);
    /** nvmlDeviceGetAccountingPids */
    DLSYM_HOOK_FUNC(nvmlDeviceGetAccountingPids);
    /** nvmlDeviceGetAccountingStats */
    DLSYM_HOOK_FUNC(nvmlDeviceGetAccountingStats);
    /** nvmlDeviceGetActiveVgpus */
    DLSYM_HOOK_FUNC(nvmlDeviceGetActiveVgpus);
    /** nvmlDeviceGetAPIRestriction */
    DLSYM_HOOK_FUNC(nvmlDeviceGetAPIRestriction);
    /** nvmlDeviceGetApplicationsClock */
    DLSYM_HOOK_FUNC(nvmlDeviceGetApplicationsClock);
    /** nvmlDeviceGetAutoBoostedClocksEnabled */
    DLSYM_HOOK_FUNC(nvmlDeviceGetAutoBoostedClocksEnabled);
    /** nvmlDeviceGetBAR1MemoryInfo */
    DLSYM_HOOK_FUNC(nvmlDeviceGetBAR1MemoryInfo);
    /** nvmlDeviceGetBoardId */
    DLSYM_HOOK_FUNC(nvmlDeviceGetBoardId);
    /** nvmlDeviceGetBoardPartNumber */
    DLSYM_HOOK_FUNC(nvmlDeviceGetBoardPartNumber);
    /** nvmlDeviceGetBrand */
    DLSYM_HOOK_FUNC(nvmlDeviceGetBrand);
    /** nvmlDeviceGetBridgeChipInfo */
    DLSYM_HOOK_FUNC(nvmlDeviceGetBridgeChipInfo);
    /** nvmlDeviceGetClock */
    DLSYM_HOOK_FUNC(nvmlDeviceGetClock);
    /** nvmlDeviceGetClockInfo */
    DLSYM_HOOK_FUNC(nvmlDeviceGetClockInfo);
    /** nvmlDeviceGetComputeMode */
    DLSYM_HOOK_FUNC(nvmlDeviceGetComputeMode);
    /** nvmlDeviceGetCount_v2 */
    DLSYM_HOOK_FUNC(nvmlDeviceGetCount_v2);
    /** nvmlDeviceGetCpuAffinity */
    DLSYM_HOOK_FUNC(nvmlDeviceGetCpuAffinity);
    /** nvmlDeviceGetCreatableVgpus */
    DLSYM_HOOK_FUNC(nvmlDeviceGetCreatableVgpus);
    /** nvmlDeviceGetCudaComputeCapability */
    DLSYM_HOOK_FUNC(nvmlDeviceGetCudaComputeCapability);
    /** nvmlDeviceGetCurrentClocksThrottleReasons */
    DLSYM_HOOK_FUNC(nvmlDeviceGetCurrentClocksThrottleReasons);
    /** nvmlDeviceGetCurrPcieLinkGeneration */
    DLSYM_HOOK_FUNC(nvmlDeviceGetCurrPcieLinkGeneration);
    /** nvmlDeviceGetCurrPcieLinkWidth */
    DLSYM_HOOK_FUNC(nvmlDeviceGetCurrPcieLinkWidth);
    /** nvmlDeviceGetDecoderUtilization */
    DLSYM_HOOK_FUNC(nvmlDeviceGetDecoderUtilization);
    /** nvmlDeviceGetDefaultApplicationsClock */
    DLSYM_HOOK_FUNC(nvmlDeviceGetDefaultApplicationsClock);
    /** nvmlDeviceGetDetailedEccErrors */
    DLSYM_HOOK_FUNC(nvmlDeviceGetDetailedEccErrors);
    /** nvmlDeviceGetDisplayActive */
    DLSYM_HOOK_FUNC(nvmlDeviceGetDisplayActive);
    /** nvmlDeviceGetDisplayMode */
    DLSYM_HOOK_FUNC(nvmlDeviceGetDisplayMode);
    /** nvmlDeviceGetDriverModel */
    DLSYM_HOOK_FUNC(nvmlDeviceGetDriverModel);
    /** nvmlDeviceGetEccMode */
    DLSYM_HOOK_FUNC(nvmlDeviceGetEccMode);
    /** nvmlDeviceGetEncoderCapacity */
    DLSYM_HOOK_FUNC(nvmlDeviceGetEncoderCapacity);
    /** nvmlDeviceGetEncoderSessions */
    DLSYM_HOOK_FUNC(nvmlDeviceGetEncoderSessions);
    /** nvmlDeviceGetEncoderStats */
    DLSYM_HOOK_FUNC(nvmlDeviceGetEncoderStats);
    /** nvmlDeviceGetEncoderUtilization */
    DLSYM_HOOK_FUNC(nvmlDeviceGetEncoderUtilization);
    /** nvmlDeviceGetEnforcedPowerLimit */
    DLSYM_HOOK_FUNC(nvmlDeviceGetEnforcedPowerLimit);
    /** nvmlDeviceGetFanSpeed */
    DLSYM_HOOK_FUNC(nvmlDeviceGetFanSpeed);
    /** nvmlDeviceGetFanSpeed_v2 */
    DLSYM_HOOK_FUNC(nvmlDeviceGetFanSpeed_v2);
    /** nvmlDeviceGetFieldValues */
    DLSYM_HOOK_FUNC(nvmlDeviceGetFieldValues);
    /** nvmlDeviceGetGpuOperationMode */
    DLSYM_HOOK_FUNC(nvmlDeviceGetGpuOperationMode);
    /** nvmlDeviceGetGraphicsRunningProcesses */
    DLSYM_HOOK_FUNC(nvmlDeviceGetGraphicsRunningProcesses);
    /** nvmlDeviceGetGridLicensableFeatures */
    DLSYM_HOOK_FUNC(nvmlDeviceGetGridLicensableFeatures);
    /** nvmlDeviceGetHandleByIndex_v2 */
    DLSYM_HOOK_FUNC(nvmlDeviceGetHandleByIndex_v2);
    /** nvmlDeviceGetHandleByPciBusId */
    DLSYM_HOOK_FUNC(nvmlDeviceGetHandleByPciBusId);
    /** nvmlDeviceGetHandleByPciBusId_v2 */
    DLSYM_HOOK_FUNC(nvmlDeviceGetHandleByPciBusId_v2);
    /** nvmlDeviceGetHandleBySerial */
    DLSYM_HOOK_FUNC(nvmlDeviceGetHandleBySerial);
    /** nvmlDeviceGetHandleByUUID */
    DLSYM_HOOK_FUNC(nvmlDeviceGetHandleByUUID);
    /** nvmlDeviceGetIndex */
    DLSYM_HOOK_FUNC(nvmlDeviceGetIndex);
    /** nvmlDeviceGetInforomConfigurationChecksum */
    DLSYM_HOOK_FUNC(nvmlDeviceGetInforomConfigurationChecksum);
    /** nvmlDeviceGetInforomImageVersion */
    DLSYM_HOOK_FUNC(nvmlDeviceGetInforomImageVersion);
    /** nvmlDeviceGetInforomVersion */
    DLSYM_HOOK_FUNC(nvmlDeviceGetInforomVersion);
    /** nvmlDeviceGetMaxClockInfo */
    DLSYM_HOOK_FUNC(nvmlDeviceGetMaxClockInfo);
    /** nvmlDeviceGetMaxCustomerBoostClock */
    DLSYM_HOOK_FUNC(nvmlDeviceGetMaxCustomerBoostClock);
    /** nvmlDeviceGetMaxPcieLinkGeneration */
    DLSYM_HOOK_FUNC(nvmlDeviceGetMaxPcieLinkGeneration);
    /** nvmlDeviceGetMaxPcieLinkWidth */
    DLSYM_HOOK_FUNC(nvmlDeviceGetMaxPcieLinkWidth);
    /** nvmlDeviceGetMemoryErrorCounter */
    DLSYM_HOOK_FUNC(nvmlDeviceGetMemoryErrorCounter);
    /** nvmlDeviceGetMemoryInfo */
    DLSYM_HOOK_FUNC(nvmlDeviceGetMemoryInfo);
    /** nvmlDeviceGetMemoryInfo_v2*/
    DLSYM_HOOK_FUNC(nvmlDeviceGetMemoryInfo_v2);
    /** nvmlDeviceGetMinorNumber */
    DLSYM_HOOK_FUNC(nvmlDeviceGetMinorNumber);
    /** nvmlDeviceGetMPSComputeRunningProcesses */
    DLSYM_HOOK_FUNC(nvmlDeviceGetMPSComputeRunningProcesses);
    /** nvmlDeviceGetMultiGpuBoard */
    DLSYM_HOOK_FUNC(nvmlDeviceGetMultiGpuBoard);
    /** nvmlDeviceGetName */
    DLSYM_HOOK_FUNC(nvmlDeviceGetName);
    /** nvmlDeviceGetNvLinkCapability */
    DLSYM_HOOK_FUNC(nvmlDeviceGetNvLinkCapability);
    /** nvmlDeviceGetNvLinkErrorCounter */
    DLSYM_HOOK_FUNC(nvmlDeviceGetNvLinkErrorCounter);
    /** nvmlDeviceGetNvLinkRemotePciInfo */
    DLSYM_HOOK_FUNC(nvmlDeviceGetNvLinkRemotePciInfo);
    /** nvmlDeviceGetNvLinkRemotePciInfo_v2 */
    DLSYM_HOOK_FUNC(nvmlDeviceGetNvLinkRemotePciInfo_v2);
    /** nvmlDeviceGetNvLinkState */
    DLSYM_HOOK_FUNC(nvmlDeviceGetNvLinkState);
    /** nvmlDeviceGetNvLinkUtilizationControl */
    DLSYM_HOOK_FUNC(nvmlDeviceGetNvLinkUtilizationControl);
    /** nvmlDeviceGetNvLinkUtilizationCounter */
    DLSYM_HOOK_FUNC(nvmlDeviceGetNvLinkUtilizationCounter);
    /** nvmlDeviceGetNvLinkVersion */
    DLSYM_HOOK_FUNC(nvmlDeviceGetNvLinkVersion);
    /** nvmlDeviceGetP2PStatus */
    DLSYM_HOOK_FUNC(nvmlDeviceGetP2PStatus);
    /** nvmlDeviceGetPcieReplayCounter */
    DLSYM_HOOK_FUNC(nvmlDeviceGetPcieReplayCounter);
    /** nvmlDeviceGetPcieThroughput */
    DLSYM_HOOK_FUNC(nvmlDeviceGetPcieThroughput);
    /** nvmlDeviceGetPciInfo_v2 */
    DLSYM_HOOK_FUNC(nvmlDeviceGetPciInfo_v2);
    /** nvmlDeviceGetPciInfo_v3 */
    DLSYM_HOOK_FUNC(nvmlDeviceGetPciInfo_v3);
    /** nvmlDeviceGetPerformanceState */
    DLSYM_HOOK_FUNC(nvmlDeviceGetPerformanceState);
    /** nvmlDeviceGetPersistenceMode */
    DLSYM_HOOK_FUNC(nvmlDeviceGetPersistenceMode);
    /** nvmlDeviceGetPowerManagementDefaultLimit */
    DLSYM_HOOK_FUNC(nvmlDeviceGetPowerManagementDefaultLimit);
    /** nvmlDeviceGetPowerManagementLimit */
    DLSYM_HOOK_FUNC(nvmlDeviceGetPowerManagementLimit);
    /** nvmlDeviceGetPowerManagementLimitConstraints */
    DLSYM_HOOK_FUNC(nvmlDeviceGetPowerManagementLimitConstraints);
    /** nvmlDeviceGetPowerManagementMode */
    DLSYM_HOOK_FUNC(nvmlDeviceGetPowerManagementMode);
    /** nvmlDeviceGetPowerState */
    DLSYM_HOOK_FUNC(nvmlDeviceGetPowerState);
    /** nvmlDeviceGetPowerUsage */
    DLSYM_HOOK_FUNC(nvmlDeviceGetPowerUsage);
    /** nvmlDeviceGetRetiredPages */
    DLSYM_HOOK_FUNC(nvmlDeviceGetRetiredPages);
    /** nvmlDeviceGetRetiredPagesPendingStatus */
    DLSYM_HOOK_FUNC(nvmlDeviceGetRetiredPagesPendingStatus);
    /** nvmlDeviceGetSamples */
    DLSYM_HOOK_FUNC(nvmlDeviceGetSamples);
    /** nvmlDeviceGetSerial */
    DLSYM_HOOK_FUNC(nvmlDeviceGetSerial);
    /** nvmlDeviceGetSupportedClocksThrottleReasons */
    DLSYM_HOOK_FUNC(nvmlDeviceGetSupportedClocksThrottleReasons);
    /** nvmlDeviceGetSupportedEventTypes */
    DLSYM_HOOK_FUNC(nvmlDeviceGetSupportedEventTypes);
    /** nvmlDeviceGetSupportedGraphicsClocks */
    DLSYM_HOOK_FUNC(nvmlDeviceGetSupportedGraphicsClocks);
    /** nvmlDeviceGetSupportedMemoryClocks */
    DLSYM_HOOK_FUNC(nvmlDeviceGetSupportedMemoryClocks);
    /** nvmlDeviceGetSupportedVgpus */
    DLSYM_HOOK_FUNC(nvmlDeviceGetSupportedVgpus);
    /** nvmlDeviceGetTemperature */
    DLSYM_HOOK_FUNC(nvmlDeviceGetTemperature);
    /** nvmlDeviceGetTemperatureThreshold */
    DLSYM_HOOK_FUNC(nvmlDeviceGetTemperatureThreshold);
    /** nvmlDeviceGetTopologyCommonAncestor */
    DLSYM_HOOK_FUNC(nvmlDeviceGetTopologyCommonAncestor);
    /** nvmlDeviceGetTopologyNearestGpus */
    DLSYM_HOOK_FUNC(nvmlDeviceGetTopologyNearestGpus);
    /** nvmlDeviceGetTotalEccErrors */
    DLSYM_HOOK_FUNC(nvmlDeviceGetTotalEccErrors);
    /** nvmlDeviceGetTotalEnergyConsumption */
    DLSYM_HOOK_FUNC(nvmlDeviceGetTotalEnergyConsumption);
    /** nvmlDeviceGetUtilizationRates */
    DLSYM_HOOK_FUNC(nvmlDeviceGetUtilizationRates);
    /** nvmlDeviceGetUUID */
    DLSYM_HOOK_FUNC(nvmlDeviceGetUUID);
    /** nvmlDeviceGetVbiosVersion */
    DLSYM_HOOK_FUNC(nvmlDeviceGetVbiosVersion);
    /** nvmlDeviceGetVgpuMetadata */
    DLSYM_HOOK_FUNC(nvmlDeviceGetVgpuMetadata);
    /** nvmlDeviceGetVgpuProcessUtilization */
    DLSYM_HOOK_FUNC(nvmlDeviceGetVgpuProcessUtilization);
    /** nvmlDeviceGetVgpuUtilization */
    DLSYM_HOOK_FUNC(nvmlDeviceGetVgpuUtilization);
    /** nvmlDeviceGetViolationStatus */
    DLSYM_HOOK_FUNC(nvmlDeviceGetViolationStatus);
    /** nvmlDeviceGetVirtualizationMode */
    DLSYM_HOOK_FUNC(nvmlDeviceGetVirtualizationMode);
    /** nvmlDeviceModifyDrainState */
    DLSYM_HOOK_FUNC(nvmlDeviceModifyDrainState);
    /** nvmlDeviceOnSameBoard */
    DLSYM_HOOK_FUNC(nvmlDeviceOnSameBoard);
    /** nvmlDeviceQueryDrainState */
    DLSYM_HOOK_FUNC(nvmlDeviceQueryDrainState);
    /** nvmlDeviceRegisterEvents */
    DLSYM_HOOK_FUNC(nvmlDeviceRegisterEvents);
    /** nvmlDeviceRemoveGpu */
    DLSYM_HOOK_FUNC(nvmlDeviceRemoveGpu);
    /** nvmlDeviceRemoveGpu_v2 */
    DLSYM_HOOK_FUNC(nvmlDeviceRemoveGpu_v2);
    /** nvmlDeviceResetApplicationsClocks */
    DLSYM_HOOK_FUNC(nvmlDeviceResetApplicationsClocks);
    /** nvmlDeviceResetNvLinkErrorCounters */
    DLSYM_HOOK_FUNC(nvmlDeviceResetNvLinkErrorCounters);
    /** nvmlDeviceResetNvLinkUtilizationCounter */
    DLSYM_HOOK_FUNC(nvmlDeviceResetNvLinkUtilizationCounter);
    /** nvmlDeviceSetAccountingMode */
    DLSYM_HOOK_FUNC(nvmlDeviceSetAccountingMode);
    /** nvmlDeviceSetAPIRestriction */
    DLSYM_HOOK_FUNC(nvmlDeviceSetAPIRestriction);
    /** nvmlDeviceSetApplicationsClocks */
    DLSYM_HOOK_FUNC(nvmlDeviceSetApplicationsClocks);
    /** nvmlDeviceSetAutoBoostedClocksEnabled */
    DLSYM_HOOK_FUNC(nvmlDeviceSetAutoBoostedClocksEnabled);
    /** nvmlDeviceSetComputeMode */
    DLSYM_HOOK_FUNC(nvmlDeviceSetComputeMode);
    /** nvmlDeviceSetCpuAffinity */
    DLSYM_HOOK_FUNC(nvmlDeviceSetCpuAffinity);
    /** nvmlDeviceSetDefaultAutoBoostedClocksEnabled */
    DLSYM_HOOK_FUNC(nvmlDeviceSetDefaultAutoBoostedClocksEnabled);
    /** nvmlDeviceSetDriverModel */
    DLSYM_HOOK_FUNC(nvmlDeviceSetDriverModel);
    /** nvmlDeviceSetEccMode */
    DLSYM_HOOK_FUNC(nvmlDeviceSetEccMode);
    /** nvmlDeviceSetGpuOperationMode */
    DLSYM_HOOK_FUNC(nvmlDeviceSetGpuOperationMode);
    /** nvmlDeviceSetNvLinkUtilizationControl */
    DLSYM_HOOK_FUNC(nvmlDeviceSetNvLinkUtilizationControl);
    /** nvmlDeviceSetPersistenceMode */
    DLSYM_HOOK_FUNC(nvmlDeviceSetPersistenceMode);
    /** nvmlDeviceSetPowerManagementLimit */
    DLSYM_HOOK_FUNC(nvmlDeviceSetPowerManagementLimit);
    /** nvmlDeviceSetVirtualizationMode */
    DLSYM_HOOK_FUNC(nvmlDeviceSetVirtualizationMode);
    /** nvmlDeviceValidateInforom */
    DLSYM_HOOK_FUNC(nvmlDeviceValidateInforom);
    /** nvmlEventSetCreate */
    DLSYM_HOOK_FUNC(nvmlEventSetCreate);
    /** nvmlEventSetFree */
    DLSYM_HOOK_FUNC(nvmlEventSetFree);
    /** nvmlEventSetWait */
    DLSYM_HOOK_FUNC(nvmlEventSetWait);
    /** nvmlGetVgpuCompatibility */
    DLSYM_HOOK_FUNC(nvmlGetVgpuCompatibility);
    /** nvmlInit_v2 */
    DLSYM_HOOK_FUNC(nvmlInit_v2);
    /** nvmlInitWithFlags */
    DLSYM_HOOK_FUNC(nvmlInitWithFlags);
    /** nvmlInternalGetExportTable */
    DLSYM_HOOK_FUNC(nvmlInternalGetExportTable);
    /** nvmlSystemGetCudaDriverVersion */
    DLSYM_HOOK_FUNC(nvmlSystemGetCudaDriverVersion);
    /** nvmlSystemGetCudaDriverVersion_v2 */
    DLSYM_HOOK_FUNC(nvmlSystemGetCudaDriverVersion_v2);
    /** nvmlSystemGetDriverVersion */
    DLSYM_HOOK_FUNC(nvmlSystemGetDriverVersion);
    /** nvmlSystemGetHicVersion */
    DLSYM_HOOK_FUNC(nvmlSystemGetHicVersion);
    /** nvmlSystemGetNVMLVersion */
    DLSYM_HOOK_FUNC(nvmlSystemGetNVMLVersion);
    /** nvmlSystemGetProcessName */
    DLSYM_HOOK_FUNC(nvmlSystemGetProcessName);
    /** nvmlSystemGetTopologyGpuSet */
    DLSYM_HOOK_FUNC(nvmlSystemGetTopologyGpuSet);
    /** nvmlUnitGetCount */
    DLSYM_HOOK_FUNC(nvmlUnitGetCount);
    /** nvmlUnitGetDevices */
    DLSYM_HOOK_FUNC(nvmlUnitGetDevices);
    /** nvmlUnitGetFanSpeedInfo */
    DLSYM_HOOK_FUNC(nvmlUnitGetFanSpeedInfo);
    /** nvmlUnitGetHandleByIndex */
    DLSYM_HOOK_FUNC(nvmlUnitGetHandleByIndex);
    /** nvmlUnitGetLedState */
    DLSYM_HOOK_FUNC(nvmlUnitGetLedState);
    /** nvmlUnitGetPsuInfo */
    DLSYM_HOOK_FUNC(nvmlUnitGetPsuInfo);
    /** nvmlUnitGetTemperature */
    DLSYM_HOOK_FUNC(nvmlUnitGetTemperature);
    /** nvmlUnitGetUnitInfo */
    DLSYM_HOOK_FUNC(nvmlUnitGetUnitInfo);
    /** nvmlUnitSetLedState */
    DLSYM_HOOK_FUNC(nvmlUnitSetLedState);
    /** nvmlVgpuInstanceGetEncoderCapacity */
    DLSYM_HOOK_FUNC(nvmlVgpuInstanceGetEncoderCapacity);
    /** nvmlVgpuInstanceGetEncoderSessions */
    DLSYM_HOOK_FUNC(nvmlVgpuInstanceGetEncoderSessions);
    /** nvmlVgpuInstanceGetEncoderStats */
    DLSYM_HOOK_FUNC(nvmlVgpuInstanceGetEncoderStats);
    /** nvmlVgpuInstanceGetFbUsage */
    DLSYM_HOOK_FUNC(nvmlVgpuInstanceGetFbUsage);
    /** nvmlVgpuInstanceGetFrameRateLimit */
    DLSYM_HOOK_FUNC(nvmlVgpuInstanceGetFrameRateLimit);
    /** nvmlVgpuInstanceGetLicenseStatus */
    DLSYM_HOOK_FUNC(nvmlVgpuInstanceGetLicenseStatus);
    /** nvmlVgpuInstanceGetMetadata */
    DLSYM_HOOK_FUNC(nvmlVgpuInstanceGetMetadata);
    /** nvmlVgpuInstanceGetType */
    DLSYM_HOOK_FUNC(nvmlVgpuInstanceGetType);
    /** nvmlVgpuInstanceGetUUID */
    DLSYM_HOOK_FUNC(nvmlVgpuInstanceGetUUID);
    /** nvmlVgpuInstanceGetVmDriverVersion */
    DLSYM_HOOK_FUNC(nvmlVgpuInstanceGetVmDriverVersion);
    /** nvmlVgpuInstanceGetVmID */
    DLSYM_HOOK_FUNC(nvmlVgpuInstanceGetVmID);
    /** nvmlVgpuInstanceSetEncoderCapacity */
    DLSYM_HOOK_FUNC(nvmlVgpuInstanceSetEncoderCapacity);
    /** nvmlVgpuTypeGetClass */
    DLSYM_HOOK_FUNC(nvmlVgpuTypeGetClass);
    /** nvmlVgpuTypeGetDeviceID */
    DLSYM_HOOK_FUNC(nvmlVgpuTypeGetDeviceID);
    /** nvmlVgpuTypeGetFramebufferSize */
    DLSYM_HOOK_FUNC(nvmlVgpuTypeGetFramebufferSize);
    /** nvmlVgpuTypeGetFrameRateLimit */
    DLSYM_HOOK_FUNC(nvmlVgpuTypeGetFrameRateLimit);
    /** nvmlVgpuTypeGetLicense */
    DLSYM_HOOK_FUNC(nvmlVgpuTypeGetLicense);
    /** nvmlVgpuTypeGetMaxInstances */
    DLSYM_HOOK_FUNC(nvmlVgpuTypeGetMaxInstances);
    /** nvmlVgpuTypeGetName */
    DLSYM_HOOK_FUNC(nvmlVgpuTypeGetName);
    /** nvmlVgpuTypeGetNumDisplayHeads */
    DLSYM_HOOK_FUNC(nvmlVgpuTypeGetNumDisplayHeads);
    /** nvmlVgpuTypeGetResolution */
    DLSYM_HOOK_FUNC(nvmlVgpuTypeGetResolution);
    /** nvmlDeviceGetFBCSessions */
    DLSYM_HOOK_FUNC(nvmlDeviceGetFBCSessions);
    /** nvmlDeviceGetFBCStats */
    DLSYM_HOOK_FUNC(nvmlDeviceGetFBCStats);
    /** nvmlDeviceGetGridLicensableFeatures_v2 */
    DLSYM_HOOK_FUNC(nvmlDeviceGetGridLicensableFeatures_v2);
    /** nvmlDeviceGetRetiredPages_v2 */
    DLSYM_HOOK_FUNC(nvmlDeviceGetRetiredPages_v2);
    /** nvmlDeviceResetGpuLockedClocks */
    DLSYM_HOOK_FUNC(nvmlDeviceResetGpuLockedClocks);
    /** nvmlDeviceSetGpuLockedClocks */
    DLSYM_HOOK_FUNC(nvmlDeviceSetGpuLockedClocks);
    /** nvmlVgpuInstanceGetAccountingMode */
    DLSYM_HOOK_FUNC(nvmlVgpuInstanceGetAccountingMode);
    /** nvmlVgpuInstanceGetAccountingPids */
    DLSYM_HOOK_FUNC(nvmlVgpuInstanceGetAccountingPids);
    /** nvmlVgpuInstanceGetAccountingStats */
    DLSYM_HOOK_FUNC(nvmlVgpuInstanceGetAccountingStats);
    /** nvmlVgpuInstanceGetFBCSessions */
    DLSYM_HOOK_FUNC(nvmlVgpuInstanceGetFBCSessions);
    /** nvmlVgpuInstanceGetFBCStats */
    DLSYM_HOOK_FUNC(nvmlVgpuInstanceGetFBCStats);
    /** nvmlVgpuTypeGetMaxInstancesPerVm */
    DLSYM_HOOK_FUNC(nvmlVgpuTypeGetMaxInstancesPerVm);
    /** nvmlGetVgpuVersion */
    DLSYM_HOOK_FUNC(nvmlGetVgpuVersion);
    /** nvmlSetVgpuVersion */
    DLSYM_HOOK_FUNC(nvmlSetVgpuVersion);
    /** nvmlDeviceGetGridLicensableFeatures_v3 */
    DLSYM_HOOK_FUNC(nvmlDeviceGetGridLicensableFeatures_v3);
    /** nvmlDeviceGetHostVgpuMode */
    DLSYM_HOOK_FUNC(nvmlDeviceGetHostVgpuMode);
    /** nvmlDeviceGetPgpuMetadataString */
    DLSYM_HOOK_FUNC(nvmlDeviceGetPgpuMetadataString);
    /** nvmlVgpuInstanceGetEccMode */
    DLSYM_HOOK_FUNC(nvmlVgpuInstanceGetEccMode);
    /** nvmlComputeInstanceDestroy */
    DLSYM_HOOK_FUNC(nvmlComputeInstanceDestroy);
    /** nvmlComputeInstanceGetInfo */
    DLSYM_HOOK_FUNC(nvmlComputeInstanceGetInfo);
    /** nvmlDeviceCreateGpuInstance */
    DLSYM_HOOK_FUNC(nvmlDeviceCreateGpuInstance);
    /** nvmlDeviceGetArchitecture */
    DLSYM_HOOK_FUNC(nvmlDeviceGetArchitecture);
    /** nvmlDeviceGetAttributes */
    DLSYM_HOOK_FUNC(nvmlDeviceGetAttributes);
    /** nvmlDeviceGetAttributes_v2 */
    DLSYM_HOOK_FUNC(nvmlDeviceGetAttributes_v2);
    /** nvmlDeviceGetComputeInstanceId */
    DLSYM_HOOK_FUNC(nvmlDeviceGetComputeInstanceId);
    /** nvmlDeviceGetCpuAffinityWithinScope */
    DLSYM_HOOK_FUNC(nvmlDeviceGetCpuAffinityWithinScope);
    /** nvmlDeviceGetDeviceHandleFromMigDeviceHandle */
    DLSYM_HOOK_FUNC(nvmlDeviceGetDeviceHandleFromMigDeviceHandle);
    /** nvmlDeviceGetGpuInstanceById */
    DLSYM_HOOK_FUNC(nvmlDeviceGetGpuInstanceById);
    /** nvmlDeviceGetGpuInstanceId */
    DLSYM_HOOK_FUNC(nvmlDeviceGetGpuInstanceId);
    /** nvmlDeviceGetGpuInstancePossiblePlacements */
    DLSYM_HOOK_FUNC(nvmlDeviceGetGpuInstancePossiblePlacements);
    /** nvmlDeviceGetGpuInstanceProfileInfo */
    DLSYM_HOOK_FUNC(nvmlDeviceGetGpuInstanceProfileInfo);
    /** nvmlDeviceGetGpuInstanceRemainingCapacity */
    DLSYM_HOOK_FUNC(nvmlDeviceGetGpuInstanceRemainingCapacity);
    /** nvmlDeviceGetGpuInstances */
    DLSYM_HOOK_FUNC(nvmlDeviceGetGpuInstances);
    /** nvmlDeviceGetMaxMigDeviceCount */
    DLSYM_HOOK_FUNC(nvmlDeviceGetMaxMigDeviceCount);
    /** nvmlDeviceGetMemoryAffinity */
    DLSYM_HOOK_FUNC(nvmlDeviceGetMemoryAffinity);
    /** nvmlDeviceGetMigDeviceHandleByIndex */
    DLSYM_HOOK_FUNC(nvmlDeviceGetMigDeviceHandleByIndex);
    /** nvmlDeviceGetMigMode */
    DLSYM_HOOK_FUNC(nvmlDeviceGetMigMode);
    /** nvmlDeviceGetRemappedRows */
    DLSYM_HOOK_FUNC(nvmlDeviceGetRemappedRows);
    /** nvmlDeviceGetRowRemapperHistogram */
    DLSYM_HOOK_FUNC(nvmlDeviceGetRowRemapperHistogram);
    /** nvmlDeviceIsMigDeviceHandle */
    DLSYM_HOOK_FUNC(nvmlDeviceIsMigDeviceHandle);
    /** nvmlDeviceSetMigMode */
    DLSYM_HOOK_FUNC(nvmlDeviceSetMigMode);
    /** nvmlEventSetWait_v2 */
    DLSYM_HOOK_FUNC(nvmlEventSetWait_v2);
    /** nvmlGpuInstanceCreateComputeInstance */
    DLSYM_HOOK_FUNC(nvmlGpuInstanceCreateComputeInstance);
    /** nvmlGpuInstanceDestroy */
    DLSYM_HOOK_FUNC(nvmlGpuInstanceDestroy);
    /** nvmlGpuInstanceGetComputeInstanceById */
    DLSYM_HOOK_FUNC(nvmlGpuInstanceGetComputeInstanceById);
    /** nvmlGpuInstanceGetComputeInstanceProfileInfo */
    DLSYM_HOOK_FUNC(nvmlGpuInstanceGetComputeInstanceProfileInfo);
    /** nvmlGpuInstanceGetComputeInstanceRemainingCapacity */
    DLSYM_HOOK_FUNC(nvmlGpuInstanceGetComputeInstanceRemainingCapacity);
    /** nvmlGpuInstanceGetComputeInstances */
    DLSYM_HOOK_FUNC(nvmlGpuInstanceGetComputeInstances);
    /** nvmlGpuInstanceGetInfo */
    DLSYM_HOOK_FUNC(nvmlGpuInstanceGetInfo);
    /** nvmlVgpuInstanceClearAccountingPids */
    DLSYM_HOOK_FUNC(nvmlVgpuInstanceClearAccountingPids);
    /** nvmlVgpuInstanceGetMdevUUID */
    DLSYM_HOOK_FUNC(nvmlVgpuInstanceGetMdevUUID);
    /** nvmlComputeInstanceGetInfo_v2 */
    DLSYM_HOOK_FUNC(nvmlComputeInstanceGetInfo_v2);
    /** nvmlDeviceGetComputeRunningProcesses_v2 */
    DLSYM_HOOK_FUNC(nvmlDeviceGetComputeRunningProcesses_v2);
    /** nvmlDeviceGetGraphicsRunningProcesses_v2 */
    DLSYM_HOOK_FUNC(nvmlDeviceGetGraphicsRunningProcesses_v2);
    /** nvmlDeviceSetTemperatureThreshold */
    DLSYM_HOOK_FUNC(nvmlDeviceSetTemperatureThreshold);
    /** nvmlVgpuInstanceGetGpuInstanceId */
    DLSYM_HOOK_FUNC(nvmlVgpuInstanceGetGpuInstanceId);
    /** nvmlVgpuTypeGetGpuInstanceProfileId */
    DLSYM_HOOK_FUNC(nvmlVgpuTypeGetGpuInstanceProfileId);
    return NULL;
}

#undef DLSYM_HOOK_FUNC

static void preInit(void) {
    LOG_MSG("Initializing.....");
    ENSURE_INITIALIZED();
    pthread_atfork(hostpid_broker_admission_fork_prepare,
                   hostpid_broker_admission_fork_parent,
                   childReinitPostInit);
}

int driver_admission_enabled(void) {
    return hostpid_broker_enabled(getenv("LIBVGPU_HOSTPID_BROKER")) &&
           hostpid_broker_enabled(getenv("LIBVGPU_DRIVER_ADMISSION"));
}

// Set while this thread detects its host PID. The fallback path holds the
// node-wide lock and retains and releases a primary context to probe.
static __thread int in_hostpid_init;
static int admission_miss_logged;
// Set after the broker takes a request and sends no reply within the wait
// (a silent broker, or a queue longer than the wait). Each later call would
// wait the full time again, so this process stops asking for the rest of
// its life; a forked child asks again.
static int admission_timed_out;

int driver_admission_acquire(hostpid_driver_admission_operation_t operation) {
    int lease_fd = -1;

    // Host PID detection takes no permit, so no thread waits for one while
    // it holds the node-wide fallback lock.
    if (!driver_admission_enabled() || in_hostpid_init ||
        __atomic_load_n(&admission_timed_out, __ATOMIC_RELAXED)) {
        return -1;
    }
    // Admission only smooths bursts, so a missing permit never fails the call.
    if (hostpid_broker_acquire_driver_admission_trusted(operation,
                                                        &lease_fd) != 0) {
        int saved_errno = errno;

        if (saved_errno == ETIMEDOUT) {
            __atomic_store_n(&admission_timed_out, 1, __ATOMIC_RELAXED);
        }
        if (!__atomic_exchange_n(&admission_miss_logged, 1, __ATOMIC_RELAXED)) {
            LOG_WARN("No driver admission permit, calling the driver anyway: %s",
                     strerror(saved_errno));
        } else {
            LOG_DEBUG("No driver admission permit: %s", strerror(saved_errno));
        }
        return -1;
    }
    return lease_fd;
}

void driver_admission_release(int *lease_fd) {
    hostpid_broker_release_driver_admission(lease_fd);
}

void driver_admission_cleanup(void *lease_fd) {
    driver_admission_release(lease_fd);
}

void postInit(){
    allocator_init();
    map_cuda_visible_devices();
    print_all();
    LOG_MSG("Initialized");
    env_utilization_switch = set_env_utilization_switch();
}

/* Host PID detection takes the node-wide postinit lock and creates and
 * destroys a primary context a few times, about half a second per process.
 * Run it on first GPU use instead of in cuInit so processes that only
 * initialize the driver (compiler children, tools) do not queue on the lock. */
static void hostpidInit(void) {
    ensure_post_init();
    /* Found by the Vulkan probe: probing again would fail. Not sized from the
     * process's NVML usage, which includes its Vulkan memory. */
    if (__atomic_load_n(&pidfound, __ATOMIC_ACQUIRE) == 1) {
        init_utilization_watcher();
        return;
    }
    int broker_enabled = hostpid_broker_enabled(
        getenv("LIBVGPU_HOSTPID_BROKER"));
    nvmlReturn_t res;
    if (broker_enabled) {
        res = set_task_pid_from_broker();
        // Retry only a failed query. NVML cannot repair a missing shared slot.
        if (res == NVML_ERROR_UNKNOWN) {
            struct timespec deadline;

            // Always take the node-wide fallback lock before the cache lock.
            if (hostpid_fallback_lock_deadline_after_ms(
                    &deadline, HOSTPID_FALLBACK_LOCK_TIMEOUT_MS) != 0) {
                LOG_WARN("Skipped host PID detection because the fallback "
                         "deadline failed: %s", strerror(errno));
                res = NVML_ERROR_UNKNOWN;
            } else if (hostpid_fallback_lock_wait_until(&deadline) == 0) {
                // Waits while the Vulkan probe of this process holds it.
                int lock_acquired = lock_postinit();

                if (lock_acquired) {
                    // That probe may have found it meanwhile: probing again would fail.
                    res = __atomic_load_n(&pidfound, __ATOMIC_ACQUIRE) == 1 ? NVML_SUCCESS : set_task_pid();
                    // Recorded under the lock, so a Vulkan probe waiting for it sees it.
                    if (res == NVML_SUCCESS) __atomic_store_n(&pidfound, 1, __ATOMIC_RELEASE);
                    unlock_postinit();
                } else {
                    LOG_WARN("Skipped host PID detection because the postinit "
                             "lock failed");
                    res = NVML_ERROR_UNKNOWN;
                }
                if (hostpid_fallback_lock_release() != 0) {
                    LOG_ERROR("Failed to release host PID fallback lock: %s",
                              strerror(errno));
                }
            } else {
                LOG_WARN("Skipped host PID detection because the fallback "
                         "lock failed: %s", strerror(errno));
                res = NVML_ERROR_UNKNOWN;
            }
        }
    } else {
        // Use the process-death-safe shared file lock to serialize host PID detection
        int lock_acquired = lock_postinit();
        res = NVML_SUCCESS;

        if (lock_acquired) {
            // The Vulkan probe may have found it while this waited: probing again would fail.
            res = __atomic_load_n(&pidfound, __ATOMIC_ACQUIRE) == 1 ? NVML_SUCCESS : set_task_pid();
            if (res == NVML_SUCCESS) __atomic_store_n(&pidfound, 1, __ATOMIC_RELEASE);
            unlock_postinit();
        } else {
            LOG_WARN("Skipped host PID detection because the postinit lock failed");
            res = NVML_ERROR_UNKNOWN;
        }
    }

    /* The Vulkan probe may have set it while this waited for the lock: never replace its 1. */
    if (res != NVML_SUCCESS) {
        int seen = __atomic_load_n(&pidfound, __ATOMIC_ACQUIRE);
        while (seen != 1 &&
               !__atomic_compare_exchange_n(&pidfound, &seen, 0, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        }
        if (seen != 1) LOG_WARN("SET_TASK_PID FAILED - using container PID for accounting");
    } else {
        __atomic_store_n(&pidfound, 1, __ATOMIC_RELEASE);
    }

    init_utilization_watcher();
}

/* Exported for tests: pidfound itself is hidden in release builds. */
FUNC_ATTR_VISIBLE int vgpu_hostpid_found(void) {
    return pidfound;
}

// Set after the first successful cuInit; later calls return at once.
static int cuinit_succeeded;

int cuda_driver_initialized(void) {
    return __atomic_load_n(&cuinit_succeeded, __ATOMIC_ACQUIRE);
}

void childReinitPostInit() {
    hostpid_broker_admission_fork_child();
    hostpid_fallback_lock_after_fork();
    reset_lazy_context_sizing();
    reset_primary_context_retains();
    __atomic_store_n(&admission_miss_logged, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&admission_timed_out, 0, __ATOMIC_RELAXED);
    LOG_DEBUG("Reset postInit state after fork");
    post_cuinit_flag = PTHREAD_ONCE_INIT;
    hostpid_flag = PTHREAD_ONCE_INIT;
    pidfound = 0;
    __atomic_store_n(&cuinit_succeeded, 0, __ATOMIC_RELAXED);
}

int cuda_driver_loaded(void) {
    if (!ensure_dispatch()) return 0;
    return __atomic_load_n(&cuda_library_entry[CUDA_OVERRIDE_ENUM(cuInit)].fn_ptr, __ATOMIC_ACQUIRE) != NULL;
}

void ensure_post_init() {
    pthread_once(&post_cuinit_flag, (void(*) (void))postInit);
}

/* hostpidInit() retains a primary context through our own hook, which asks for
 * host PID detection again: skip that re-entry on this thread. */
void ensure_hostpid() {
    if (in_hostpid_init) return;
    in_hostpid_init = 1;
    pthread_once(&hostpid_flag, (void(*) (void))hostpidInit);
    in_hostpid_init = 0;
}

CUresult cuInit(unsigned int Flags) {
    LOG_INFO("Into cuInit");
    if (!cuda_driver_loaded()) return CUDA_ERROR_NOT_INITIALIZED;
    ENSURE_INITIALIZED();
    int lease_fd = -1;
    if (!__atomic_load_n(&cuinit_succeeded, __ATOMIC_ACQUIRE)) {
        lease_fd = driver_admission_acquire(HOSTPID_DRIVER_ADMISSION_INIT);
    }
    CUresult res;
    pthread_cleanup_push(driver_admission_cleanup, &lease_fd);
    driver_init_enter();
    res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuInit,Flags);
    driver_init_leave();
    pthread_cleanup_pop(1);
    if (res != CUDA_SUCCESS){
        LOG_ERROR("cuInit failed:%d",res);
        return res;
    }
    __atomic_store_n(&cuinit_succeeded, 1, __ATOMIC_RELEASE);
    ensure_post_init();
    return CUDA_SUCCESS;
}
