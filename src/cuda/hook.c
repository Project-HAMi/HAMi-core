#include <stdio.h>
#include <string.h>
#include "include/libcuda_hook.h"
#include "include/libvgpu.h"
#include "include/multi_func_hook.h"


typedef void* (*fp_dlsym)(void*, const char*);
extern fp_dlsym real_dlsym;

cuda_entry_t cuda_library_entry[] = {
    /* Init Part    */ 
    {.name = "cuInit"},
    /* Device Part */
    {.name = "cuDeviceGetAttribute"},
    {.name = "cuDeviceGet"},
    {.name = "cuDeviceGetCount"},
    {.name = "cuDeviceGetName"},
    {.name = "cuDeviceCanAccessPeer"},
    {.name = "cuDeviceGetP2PAttribute"},
    {.name = "cuDeviceGetByPCIBusId"},
    {.name = "cuDeviceGetPCIBusId"},
    {.name = "cuDeviceGetUuid"},
    {.name = "cuDeviceGetUuid_v2"},
    {.name = "cuDeviceGetDefaultMemPool"},
    {.name = "cuDeviceGetLuid"},
    {.name = "cuDeviceGetMemPool"},
    {.name = "cuDeviceTotalMem_v2"},
    {.name = "cuDriverGetVersion"},
    {.name = "cuDeviceGetTexture1DLinearMaxWidth"},
    {.name = "cuDeviceSetMemPool"},
    {.name = "cuFlushGPUDirectRDMAWrites"},

    /* Context Part */
    {.name = "cuDevicePrimaryCtxGetState"},
    {.name = "cuDevicePrimaryCtxRetain"},
    {.name = "cuDevicePrimaryCtxSetFlags_v2"},
    {.name = "cuDevicePrimaryCtxRelease_v2"},
    {.name = "cuCtxGetDevice"},
    {.name = "cuCtxCreate_v2"},
    {.name = "cuCtxCreate_v3"},
    {.name = "cuCtxCreate_v4"},
    {.name = "cuGreenCtxCreate"},
    {.name = "cuCtxDestroy_v2"},
    {.name = "cuCtxGetApiVersion"},
    {.name = "cuCtxGetCacheConfig"},
    {.name = "cuCtxGetCurrent"},
    {.name = "cuCtxGetFlags"},
    {.name = "cuCtxGetLimit"},
    {.name = "cuCtxGetSharedMemConfig"},
    {.name = "cuCtxGetStreamPriorityRange"},
    {.name = "cuCtxPopCurrent_v2"},
    {.name = "cuCtxPushCurrent_v2"},
    {.name = "cuCtxSetCacheConfig"},
    {.name = "cuCtxSetCurrent"},
    {.name = "cuCtxSetLimit"},
    {.name = "cuCtxSetSharedMemConfig"},
    {.name = "cuCtxSynchronize"},
    {.name = "cuGetExportTable"},
    /* Stream Part */
    {.name = "cuStreamCreate"},
    {.name = "cuStreamDestroy_v2"},
    {.name = "cuStreamSynchronize"},
    {.name = "cuStreamSynchronize_ptsz"},
    /* Memory Part */
    {.name = "cuArray3DCreate_v2"},
    {.name = "cuArrayCreate_v2"},
    {.name = "cuArrayDestroy"},
    {.name = "cuMemAlloc_v2"},
    {.name = "cuMemAllocHost_v2"},
    {.name = "cuMemAllocManaged"},
    {.name = "cuMemAllocPitch_v2"},
    {.name = "cuMemFree_v2"},
    {.name = "cuMemFreeHost"},
    {.name = "cuMemHostAlloc"},
    {.name = "cuMemHostRegister_v2"},
    {.name = "cuMemHostUnregister"},
    {.name = "cuMemcpyDtoH_v2"},
    {.name = "cuMemcpyHtoD_v2"},
    {.name = "cuMipmappedArrayCreate"},
    {.name = "cuMipmappedArrayDestroy"},
    {.name = "cuDeviceGetGraphMemAttribute"},
    {.name = "cuThreadExchangeStreamCaptureMode"},
    {.name = "cuDeviceGraphMemTrim"},
    {.name = "cuDevicePrimaryCtxReset_v2"},
    {.name = "cuCtxGetId"},
    {.name = "cuEventRecord"},
    {.name = "cuEventQuery"},
    {.name = "cuStreamGetId"},
    {.name = "cuStreamGetCtx"},
    {.name = "cuStreamGetCtx_v2"},
    {.name = "cuStreamGetDevice"},
    {.name = "cuGreenCtxDestroy"},
    {.name = "cuCtxFromGreenCtx"},
    {.name = "cuStreamBeginCapture"},
    {.name = "cuStreamBeginCapture_ptsz"},
    {.name = "cuMemGetInfo_v2"},
    {.name = "cuMemcpy"},
    {.name = "cuPointerGetAttribute"},
    {.name = "cuPointerGetAttributes"},
    {.name = "cuPointerSetAttribute"},
    {.name = "cuIpcCloseMemHandle"},
    {.name = "cuIpcGetMemHandle"},
    {.name = "cuIpcOpenMemHandle_v2"},
    {.name = "cuMemGetAddressRange_v2"},
    {.name = "cuMemcpyAsync"},
    {.name = "cuMemcpyAsync_ptsz"},
    {.name = "cuMemcpyHtoDAsync_v2_ptsz"},
    {.name = "cuMemcpyDtoHAsync_v2_ptsz"},
    {.name = "cuMemcpyDtoDAsync_v2_ptsz"},
    {.name = "cuMemsetD8Async_ptsz"},
    {.name = "cuMemsetD2D8Async_ptsz"},
    {.name = "cuMemsetD16Async_ptsz"},
    {.name = "cuMemsetD2D16Async_ptsz"},
    {.name = "cuMemsetD32Async_ptsz"},
    {.name = "cuMemsetD2D32Async_ptsz"},
    {.name = "cuLaunchKernel_ptsz"},
    {.name = "cuMemcpy2DAsync_v2_ptsz"},
    {.name = "cuMemcpy3DAsync_v2_ptsz"},
    {.name = "cuMemcpy3DPeerAsync_ptsz"},
    {.name = "cuMemcpyPeerAsync_ptsz"},
    {.name = "cuMemPrefetchAsync_ptsz"},
    {.name = "cuMemPrefetchAsync_v2_ptsz"},
    {.name = "cuLaunchCooperativeKernel_ptsz"},
    {.name = "cuMemcpy_ptds"},
    {.name = "cuMemcpyHtoD_v2_ptds"},
    {.name = "cuMemcpyDtoH_v2_ptds"},
    {.name = "cuMemcpyDtoD_v2_ptds"},
    {.name = "cuMemcpyPeer_ptds"},
    {.name = "cuMemcpy2D_v2_ptds"},
    {.name = "cuMemcpy2DUnaligned_v2_ptds"},
    {.name = "cuMemcpy3D_v2_ptds"},
    {.name = "cuMemcpy3DPeer_ptds"},
    {.name = "cuMemsetD8_v2_ptds"},
    {.name = "cuMemsetD2D8_v2_ptds"},
    {.name = "cuMemsetD16_v2_ptds"},
    {.name = "cuMemsetD2D16_v2_ptds"},
    {.name = "cuMemsetD32_v2_ptds"},
    {.name = "cuMemsetD2D32_v2_ptds"},
    {.name = "cuLaunchKernelEx_ptsz"},
    {.name = "cuMemcpyAtoD_v2"},
    {.name = "cuMemcpyDtoA_v2"},
    {.name = "cuMemcpyDtoD_v2"},
    {.name = "cuMemcpyDtoDAsync_v2"},
    {.name = "cuMemcpyDtoHAsync_v2"},
    {.name = "cuMemcpyHtoDAsync_v2"},
    {.name = "cuMemcpyPeer"},
    {.name = "cuMemcpyPeerAsync"},
    {.name = "cuMemsetD16_v2"},
    {.name = "cuMemsetD16Async"},
    {.name = "cuMemsetD2D16_v2"},
    {.name = "cuMemsetD2D16Async"},
    {.name = "cuMemsetD2D32_v2"},
    {.name = "cuMemsetD2D32Async"},
    {.name = "cuMemsetD2D8_v2"},
    {.name = "cuMemsetD2D8Async"},
    {.name = "cuMemsetD32_v2"},
    {.name = "cuMemsetD32Async"},
    {.name = "cuMemsetD8_v2"},
    {.name = "cuMemsetD8Async"},
    {.name = "cuMemAdvise"},
    {.name = "cuMemAdvise_v2"},
    {.name = "cuFuncSetCacheConfig"},
    {.name = "cuFuncSetSharedMemConfig"},
    {.name = "cuFuncGetAttribute"},
    {.name = "cuFuncSetAttribute"},
    {.name = "cuLaunchKernel"},
    {.name = "cuLaunchKernelEx"},
    {.name = "cuLaunchCooperativeKernel"},
    /* cuEvent Part */
    {.name = "cuEventCreate"},
    {.name = "cuEventDestroy_v2"},
    {.name = "cuModuleLoad"},
    {.name = "cuModuleLoadData"},
    {.name = "cuModuleLoadDataEx"},
    {.name = "cuModuleLoadFatBinary"},
    {.name = "cuModuleGetFunction"},
    {.name = "cuModuleUnload"},
    {.name = "cuModuleGetGlobal_v2"},
    {.name = "cuModuleGetTexRef"},
    {.name = "cuModuleGetSurfRef"},
    {.name = "cuLinkAddData_v2"},
    {.name = "cuLinkCreate_v2"},
    {.name = "cuLinkAddFile_v2"},
    {.name = "cuLinkComplete"},
    {.name = "cuLinkDestroy"},
    /* Virtual Memory Part */
    {.name = "cuMemAddressReserve"},
    {.name = "cuMemCreate"},
    {.name = "cuMemRelease"},
    {.name = "cuMemMap"},
    {.name = "cuStreamBeginCapture_v2"},
    {.name = "cuStreamEndCapture"},
    {.name = "cuStreamEndCapture_ptsz"},
    {.name = "cuMemUnmap"},
    {.name = "cuMemRetainAllocationHandle"},
    {.name = "cuMemImportFromShareableHandle"},
    {.name = "cuMemAllocAsync"},
    {.name = "cuMemAllocAsync_ptsz"},
    {.name = "cuMemFreeAsync"},
    {.name = "cuMemFreeAsync_ptsz"},
    {.name = "cuStreamGetCaptureInfo_v2"},
    {.name = "cuStreamGetCaptureInfo_v3"},
    {.name = "cuGraphNodeGetParams"},
    {.name = "cuGraphAddMemAllocNode"},
    {.name = "cuGraphAddNode"},
    {.name = "cuGraphAddNode_v2"},
    {.name = "cuGraphAddNode_v3"},
    {.name = "cuGraphAddMemFreeNode"},
    /* memory APIs */
    {.name = "cuMemHostGetDevicePointer_v2"},
    {.name = "cuMemHostGetFlags"},
    {.name = "cuMemPoolTrimTo"},
    {.name = "cuMemPoolSetAttribute"},
    {.name = "cuMemPoolGetAttribute"},
    {.name = "cuMemPoolSetAccess"},
    {.name = "cuMemPoolGetAccess"},
    {.name = "cuMemPoolCreate"},
    {.name = "cuMemPoolDestroy"},
    {.name = "cuMemAllocFromPoolAsync"},
    {.name = "cuMemAllocFromPoolAsync_ptsz"},
    {.name = "cuMemPoolExportToShareableHandle"},
    {.name = "cuMemPoolImportFromShareableHandle"},
    {.name = "cuMemPoolExportPointer"},
    {.name = "cuMemPoolImportPointer"},
    {.name = "cuMemcpy2D_v2"},
    {.name = "cuMemcpy2DUnaligned_v2"},
    {.name = "cuMemcpy2DAsync_v2"},
    {.name = "cuMemcpy3D_v2"},
    {.name = "cuMemcpy3DAsync_v2"},
    {.name = "cuMemcpy3DPeer"},
    {.name = "cuMemcpy3DPeerAsync"},
    {.name = "cuMemPrefetchAsync"},
    {.name = "cuMemPrefetchAsync_v2"},
    {.name = "cuMemRangeGetAttribute"},
    {.name = "cuMemRangeGetAttributes"},
    /* external resource interoperability */
    {.name = "cuImportExternalMemory"},
    {.name = "cuExternalMemoryGetMappedBuffer"},
    {.name = "cuExternalMemoryGetMappedMipmappedArray"},
    {.name = "cuDestroyExternalMemory"},
    {.name = "cuImportExternalSemaphore"},
    {.name = "cuSignalExternalSemaphoresAsync"},
    {.name = "cuWaitExternalSemaphoresAsync"},
    {.name = "cuDestroyExternalSemaphore"},
    /* Graph part */
    {.name = "cuGraphCreate"},
    {.name = "cuGraphAddKernelNode_v2"},
    {.name = "cuGraphKernelNodeGetParams_v2"},
    {.name = "cuGraphKernelNodeSetParams_v2"},
    {.name = "cuGraphAddMemcpyNode"},
    {.name = "cuGraphMemcpyNodeGetParams"},
    {.name = "cuGraphMemcpyNodeSetParams"},
    {.name = "cuGraphAddMemsetNode"},
    {.name = "cuGraphMemsetNodeGetParams"},
    {.name = "cuGraphMemsetNodeSetParams"},
    {.name = "cuGraphAddHostNode"},
    {.name = "cuGraphHostNodeGetParams"},
    {.name = "cuGraphHostNodeSetParams"},
    {.name = "cuGraphAddChildGraphNode"},
    {.name = "cuGraphChildGraphNodeGetGraph"},
    {.name = "cuGraphAddEmptyNode"},
    {.name = "cuGraphAddEventRecordNode"},
    {.name = "cuGraphEventRecordNodeGetEvent"},
    {.name = "cuGraphEventRecordNodeSetEvent"},
    {.name = "cuGraphAddEventWaitNode"},
    {.name = "cuGraphEventWaitNodeGetEvent"},
    {.name = "cuGraphEventWaitNodeSetEvent"},
    {.name = "cuGraphAddExternalSemaphoresSignalNode"},
    {.name = "cuGraphExternalSemaphoresSignalNodeGetParams"},
    {.name = "cuGraphExternalSemaphoresSignalNodeSetParams"},
    {.name = "cuGraphAddExternalSemaphoresWaitNode"},
    {.name = "cuGraphExternalSemaphoresWaitNodeGetParams"},
    {.name = "cuGraphExternalSemaphoresWaitNodeSetParams"},
    {.name = "cuGraphExecExternalSemaphoresSignalNodeSetParams"},
    {.name = "cuGraphExecExternalSemaphoresWaitNodeSetParams"},
    {.name = "cuGraphClone"},
    {.name = "cuGraphNodeFindInClone"},
    {.name = "cuGraphNodeGetType"},
    {.name = "cuGraphMemFreeNodeGetParams"},
    {.name = "cuGraphGetNodes"},
    {.name = "cuGraphGetRootNodes"},
    {.name = "cuGraphGetEdges"},
    {.name = "cuGraphGetEdges_v2"},
    {.name = "cuGraphNodeGetDependencies"},
    {.name = "cuGraphNodeGetDependencies_v2"},
    {.name = "cuGraphNodeGetDependentNodes"},
    {.name = "cuGraphNodeGetDependentNodes_v2"},
    {.name = "cuGraphAddDependencies"},
    {.name = "cuGraphAddDependencies_v2"},
    {.name = "cuGraphRemoveDependencies"},
    {.name = "cuGraphRemoveDependencies_v2"},
    {.name = "cuGraphDestroyNode"},
    {.name = "cuGraphInstantiate"},
    {.name = "cuGraphInstantiateWithFlags"},
    {.name = "cuGraphInstantiateWithParams"},
    {.name = "cuGraphInstantiateWithParams_ptsz"},
    {.name = "cuGraphUpload"},
    {.name = "cuGraphUpload_ptsz"},
    {.name = "cuGraphLaunch"},
    {.name = "cuGraphLaunch_ptsz"},
    {.name = "cuStreamBeginCapture_v2_ptsz"},
    {.name = "cuGraphExecDestroy"},
    {.name = "cuGraphExecUpdate_v2"},
    {.name = "cuGraphExecUpdate"},
    {.name = "cuGraphExecKernelNodeSetParams_v2"},
    {.name = "cuGraphExecKernelNodeSetParams"},
    {.name = "cuGraphExecNodeSetParams"},
    {.name = "cuGraphExecChildGraphNodeSetParams"},
    {.name = "cuGraphDestroy"},

    {.name = "cuGetProcAddress"},
    {.name = "cuGetProcAddress_v2"},
};

int prior_function(char tmp[500]) {
    char *pos = tmp + strlen(tmp) - 3;
    if (pos[0]=='_' && pos[1]=='v') {
        if (pos[2]=='2')
            pos[0]='\0';
        else
            pos[2]--;
        return 1;
    }
    return 0;
}

/** Load native entries without falling back across incompatible generic-node ABIs. */
void load_cuda_libraries() {
    void *table = NULL;
    int i = 0;
    const char *cuda_filename = "libcuda.so.1";
    char tmpfunc[500];

    LOG_INFO("Start hijacking");

    table = dlopen(cuda_filename, RTLD_NOW | RTLD_NODELETE);
    if (!table) {
        LOG_WARN("can't find library %s", cuda_filename);
    }

    for (i = 0; i < CUDA_ENTRY_END; i++) {
        LOG_DEBUG("LOADING %s %d",cuda_library_entry[i].name,i);
        cuda_library_entry[i].fn_ptr = real_dlsym(table, cuda_library_entry[i].name);
        if (!cuda_library_entry[i].fn_ptr) {
            cuda_library_entry[i].fn_ptr=real_dlsym(RTLD_NEXT,cuda_library_entry[i].name);
            if (!cuda_library_entry[i].fn_ptr){
                LOG_INFO("can't find function %s in %s", cuda_library_entry[i].name,cuda_filename);
                /* Older spellings of these take other arguments; leave the slot empty instead. */
                if (i == OVERRIDE_cuStreamGetCtx_v2 ||
                    i == OVERRIDE_cuGraphAddNode_v2 || i == OVERRIDE_cuGraphAddNode_v3 ||
                    i == OVERRIDE_cuGraphExecUpdate_v2 || i == OVERRIDE_cuGraphExecKernelNodeSetParams_v2)
                    continue;
                snprintf(tmpfunc, sizeof(tmpfunc), "%s", cuda_library_entry[i].name);
                while (prior_function(tmpfunc)) {
                    cuda_library_entry[i].fn_ptr=real_dlsym(RTLD_NEXT,tmpfunc);
                    if (cuda_library_entry[i].fn_ptr) {
                        LOG_INFO("found prior function %s",tmpfunc);
                        break;
                    } 
                }
            }
        }
    }
    LOG_INFO("loaded_cuda_libraries");
    if (cuda_library_entry[0].fn_ptr==NULL){
        LOG_WARN("is NULL");
    }
    dlclose(table);
}


// find func by cuda version
enum { HAMI_VERSION_MAP_CAPACITY = 32 };

typedef struct {
    const char *name;
    int32_t first;
    int32_t count;
} hami_version_bucket_t;

static hami_version_bucket_t hami_version_map[HAMI_VERSION_MAP_CAPACITY];
static int hami_version_map_ready;

static uint32_t hami_version_hash(const char *s) {
    uint32_t h = 5381;
    while (*s) h = h * 33 + (unsigned char)*s++;
    return h;
}

static void hami_version_map_build(void) {
    static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&lock);
    if (!hami_version_map_ready) {
        int32_t total = (int32_t)(sizeof(g_func_map) / sizeof(g_func_map[0]));
        for (int32_t i = 0; i < total; i++) {
            const char *name = g_func_map[i].func_name;
            uint32_t h = hami_version_hash(name);
            for (uint32_t p = 0; p < HAMI_VERSION_MAP_CAPACITY; p++) {
                uint32_t slot = (h + p) & (HAMI_VERSION_MAP_CAPACITY - 1);
                if (hami_version_map[slot].name == NULL) {
                    hami_version_map[slot].name = name;
                    hami_version_map[slot].first = i;
                    hami_version_map[slot].count = 1;
                    break;
                }
                if (strcmp(hami_version_map[slot].name, name) == 0) {
                    hami_version_map[slot].count++;
                    break;
                }
            }
        }
        __atomic_store_n(&hami_version_map_ready, 1, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&lock);
}

const char* get_real_func_name(const char* base_name,int cuda_version) {
  if (!__atomic_load_n(&hami_version_map_ready, __ATOMIC_ACQUIRE))
      hami_version_map_build();
  uint32_t h = hami_version_hash(base_name);
  for (uint32_t p = 0; p < HAMI_VERSION_MAP_CAPACITY; p++) {
      uint32_t slot = (h + p) & (HAMI_VERSION_MAP_CAPACITY - 1);
      if (hami_version_map[slot].name == NULL)
          return NULL;
      if (strcmp(hami_version_map[slot].name, base_name) != 0)
          continue;
      for (int32_t k = 0; k < hami_version_map[slot].count; k++) {
          const CudaFuncMapEntry *entry = &g_func_map[hami_version_map[slot].first + k];
          if (cuda_version >= entry->min_ver && cuda_version <= entry->max_ver)
              return entry->real_name;
      }
      return NULL;
  }
  return NULL;
}

/** Find exported hooks while keeping untracked graph APIs native. */
static int hami_graph_hook_allowed(const char *symbol) {
    static const char *const allowed[] = {
        "cuGraphAddMemAllocNode", "cuGraphAddMemFreeNode",
        "cuGraphInstantiate", "cuGraphInstantiateWithFlags",
        "cuGraphInstantiateWithParams", "cuGraphInstantiateWithParams_ptsz",
        "cuGraphLaunch", "cuGraphLaunch_ptsz",
        "cuGraphUpload", "cuGraphUpload_ptsz",
        "cuGraphExecDestroy", "cuGraphExecUpdate", "cuGraphExecUpdate_v2",
        "cuGraphExecKernelNodeSetParams", "cuGraphExecKernelNodeSetParams_v2",
        "cuGraphExecNodeSetParams", "cuGraphExecChildGraphNodeSetParams",
        "cuGraphDestroy"
    };
    if (strncmp(symbol, "cuGraph", 7) != 0)
        return 1;
    for (size_t i = 0; i < sizeof allowed / sizeof allowed[0]; i++)
        if (strcmp(allowed[i], symbol) == 0)
            return 1;
    return 0;
}

void *find_symbols_in_table(const char *symbol) {
    if (!hami_graph_hook_allowed(symbol))
        return NULL;
    char probe[512];
    size_t length = strlen(symbol);
    void *found;
    if (length + 3 < sizeof probe) {
        memcpy(probe, symbol, length);
        memcpy(probe + length, "_v3", 4);
        found = __dlsym_hook_section(NULL, probe);
        if (found != NULL)
            return found;
        memcpy(probe + length, "_v2", 4);
        found = __dlsym_hook_section(NULL, probe);
        if (found != NULL)
            return found;
    }
    return __dlsym_hook_section(NULL, symbol);
}

void *find_symbols_in_table_by_cudaversion(const char *symbol,int  cudaVersion) {
  void *pfn;
  const char *real_symbol;
  real_symbol = get_real_func_name(symbol,cudaVersion);
  if (real_symbol == NULL) {
    // if not find in multi func version def, use origin logic
    pfn = find_symbols_in_table(symbol);
  } else {
    //this symbol always has suffix like _v2,_v3
    pfn = __dlsym_hook_section(NULL, real_symbol);
  }
  return pfn;
}



/** Preserve native availability while selecting graph memory hooks and node ABIs. */
static int hami_graph_candidate(const char *symbol);

static int resolve_graph_add_proc(const char *symbol, void **pfn, int version, cuuint64_t flags,
                                  CUdriverProcAddressQueryResult *status, int v2, CUresult *result) {
    if (!hami_graph_candidate(symbol))
        return 0;
    int current = strcmp(symbol, "cuGraphAddNode_v2") == 0;
    int latest = strcmp(symbol, "cuGraphAddNode_v3") == 0;
    int trim = strcmp(symbol, "cuDeviceGraphMemTrim") == 0;
    if (!current && !trim && !latest && strcmp(symbol, "cuGraphAddNode") != 0) return 0;
    *result = v2
        ? CUDA_OVERRIDE_CALL(cuda_library_entry, cuGetProcAddress_v2, symbol, pfn, version, flags, status)
        : CUDA_OVERRIDE_CALL(cuda_library_entry, cuGetProcAddress, symbol, pfn, version, flags);
    if (*result == CUDA_SUCCESS && *pfn != NULL &&
        (!v2 || status == NULL || *status == CU_GET_PROC_ADDRESS_SUCCESS)) {
        const char *name = trim ? symbol : (latest || (!current && version >= 13040) ? "cuGraphAddNode_v3"
            : (current || version >= 12030 ? "cuGraphAddNode_v2" : "cuGraphAddNode"));
        void *hook = __dlsym_hook_section(NULL, name);
        if (strcmp(symbol, "cuGraphAddNode") == 0 && version > 13050 &&
            (*pfn != CUDA_FIND_ENTRY(cuda_library_entry, cuGraphAddNode_v3) || hook == NULL)) {
            *pfn = NULL;
            *result = CUDA_ERROR_NOT_SUPPORTED;
            if (v2 && status != NULL) *status = CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT;
            return 1;
        }
        if (hook != NULL) *pfn = hook;
    }
    return 1;
}

/** Select graph and capture hooks according to CUDA version and stream flags. */
static void *find_symbols_with_flags(const char *symbol, int cudaVersion, cuuint64_t flags) {
    if (strcmp(symbol, "cuStreamBeginCapture") == 0 && cudaVersion < 10010) {
        const char *name = flags & CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM
            ? "cuStreamBeginCapture_ptsz" : "cuStreamBeginCapture";
        return __dlsym_hook_section(NULL, name);
    }
    if (flags & CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM) {
        if (strcmp(symbol, "cuGraphLaunch") == 0)
            return __dlsym_hook_section(NULL, "cuGraphLaunch_ptsz");
        if (strcmp(symbol, "cuGraphUpload") == 0)
            return __dlsym_hook_section(NULL, "cuGraphUpload_ptsz");
        if (strcmp(symbol, "cuGraphInstantiateWithParams") == 0)
            return __dlsym_hook_section(NULL, "cuGraphInstantiateWithParams_ptsz");
        if (strcmp(symbol, "cuStreamBeginCapture") == 0 || strcmp(symbol, "cuStreamBeginCapture_v2") == 0)
            return __dlsym_hook_section(NULL, "cuStreamBeginCapture_v2_ptsz");
        if (strcmp(symbol, "cuStreamEndCapture") == 0)
            return __dlsym_hook_section(NULL, "cuStreamEndCapture_ptsz");
    }
    return find_symbols_in_table_by_cudaversion(symbol, cudaVersion);
}

/** Resolve known stream hooks while preserving native availability and stream semantics. */
typedef struct {
    const char *base, *per_thread, *legacy;
    int min_version, max_version;
} hami_stream_hook_t;

static const hami_stream_hook_t hami_stream_hooks[] = {
        {"cuMemAllocAsync", "cuMemAllocAsync_ptsz"},
        {"cuMemAllocFromPoolAsync", "cuMemAllocFromPoolAsync_ptsz"},
        {"cuMemFreeAsync", "cuMemFreeAsync_ptsz"},
        {"cuMemcpyAsync", "cuMemcpyAsync_ptsz"},
        {"cuStreamSynchronize", "cuStreamSynchronize_ptsz"},
        {"cuMemcpyHtoDAsync", "cuMemcpyHtoDAsync_v2_ptsz", "cuMemcpyHtoDAsync_v2", 3020},
        {"cuMemcpyDtoHAsync", "cuMemcpyDtoHAsync_v2_ptsz", "cuMemcpyDtoHAsync_v2", 3020},
        {"cuMemcpyDtoDAsync", "cuMemcpyDtoDAsync_v2_ptsz", "cuMemcpyDtoDAsync_v2", 3020},
        {"cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync_v2_ptsz", "cuMemcpyHtoDAsync_v2", 0},
        {"cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync_v2_ptsz", "cuMemcpyDtoHAsync_v2", 0},
        {"cuMemcpyDtoDAsync_v2", "cuMemcpyDtoDAsync_v2_ptsz", "cuMemcpyDtoDAsync_v2", 0},
        {"cuMemsetD8Async", "cuMemsetD8Async_ptsz", "cuMemsetD8Async", 0},
        {"cuMemsetD2D8Async", "cuMemsetD2D8Async_ptsz", "cuMemsetD2D8Async", 0},
        {"cuMemsetD16Async", "cuMemsetD16Async_ptsz", "cuMemsetD16Async", 0},
        {"cuMemsetD2D16Async", "cuMemsetD2D16Async_ptsz", "cuMemsetD2D16Async", 0},
        {"cuMemsetD32Async", "cuMemsetD32Async_ptsz", "cuMemsetD32Async", 0},
        {"cuMemsetD2D32Async", "cuMemsetD2D32Async_ptsz", "cuMemsetD2D32Async", 0},
        {"cuLaunchKernel", "cuLaunchKernel_ptsz", "cuLaunchKernel", 0},
        {"cuMemcpy2DAsync", "cuMemcpy2DAsync_v2_ptsz", "cuMemcpy2DAsync_v2", 3020, 0},
        {"cuMemcpy2DAsync_v2", "cuMemcpy2DAsync_v2_ptsz", "cuMemcpy2DAsync_v2", 0, 0},
        {"cuMemcpy3DAsync", "cuMemcpy3DAsync_v2_ptsz", "cuMemcpy3DAsync_v2", 3020, 0},
        {"cuMemcpy3DAsync_v2", "cuMemcpy3DAsync_v2_ptsz", "cuMemcpy3DAsync_v2", 0, 0},
        {"cuMemcpy3DPeerAsync", "cuMemcpy3DPeerAsync_ptsz", "cuMemcpy3DPeerAsync", 0, 0},
        {"cuMemcpyPeerAsync", "cuMemcpyPeerAsync_ptsz", "cuMemcpyPeerAsync", 0, 0},
        {"cuMemPrefetchAsync", "cuMemPrefetchAsync_ptsz", "cuMemPrefetchAsync", 0, 12019},
        {"cuMemPrefetchAsync", "cuMemPrefetchAsync_v2_ptsz", "cuMemPrefetchAsync_v2", 12020, 0},
        {"cuMemPrefetchAsync_v2", "cuMemPrefetchAsync_v2_ptsz", "cuMemPrefetchAsync_v2", 0, 0},
        {"cuLaunchCooperativeKernel", "cuLaunchCooperativeKernel_ptsz", "cuLaunchCooperativeKernel", 0, 0},
        {"cuMemcpy", "cuMemcpy_ptds", "cuMemcpy", 0, 0},
        {"cuMemcpyHtoD", "cuMemcpyHtoD_v2_ptds", "cuMemcpyHtoD_v2", 3020, 0},
        {"cuMemcpyHtoD_v2", "cuMemcpyHtoD_v2_ptds", "cuMemcpyHtoD_v2", 0, 0},
        {"cuMemcpyDtoH", "cuMemcpyDtoH_v2_ptds", "cuMemcpyDtoH_v2", 3020, 0},
        {"cuMemcpyDtoH_v2", "cuMemcpyDtoH_v2_ptds", "cuMemcpyDtoH_v2", 0, 0},
        {"cuMemcpyDtoD", "cuMemcpyDtoD_v2_ptds", "cuMemcpyDtoD_v2", 3020, 0},
        {"cuMemcpyDtoD_v2", "cuMemcpyDtoD_v2_ptds", "cuMemcpyDtoD_v2", 0, 0},
        {"cuMemcpyPeer", "cuMemcpyPeer_ptds", "cuMemcpyPeer", 0, 0},
        {"cuMemcpy2D", "cuMemcpy2D_v2_ptds", "cuMemcpy2D_v2", 3020, 0},
        {"cuMemcpy2D_v2", "cuMemcpy2D_v2_ptds", "cuMemcpy2D_v2", 0, 0},
        {"cuMemcpy2DUnaligned", "cuMemcpy2DUnaligned_v2_ptds", "cuMemcpy2DUnaligned_v2", 3020, 0},
        {"cuMemcpy2DUnaligned_v2", "cuMemcpy2DUnaligned_v2_ptds", "cuMemcpy2DUnaligned_v2", 0, 0},
        {"cuMemcpy3D", "cuMemcpy3D_v2_ptds", "cuMemcpy3D_v2", 3020, 0},
        {"cuMemcpy3D_v2", "cuMemcpy3D_v2_ptds", "cuMemcpy3D_v2", 0, 0},
        {"cuMemcpy3DPeer", "cuMemcpy3DPeer_ptds", "cuMemcpy3DPeer", 0, 0},
        {"cuMemsetD8", "cuMemsetD8_v2_ptds", "cuMemsetD8_v2", 3020, 0},
        {"cuMemsetD8_v2", "cuMemsetD8_v2_ptds", "cuMemsetD8_v2", 0, 0},
        {"cuMemsetD2D8", "cuMemsetD2D8_v2_ptds", "cuMemsetD2D8_v2", 3020, 0},
        {"cuMemsetD2D8_v2", "cuMemsetD2D8_v2_ptds", "cuMemsetD2D8_v2", 0, 0},
        {"cuMemsetD16", "cuMemsetD16_v2_ptds", "cuMemsetD16_v2", 3020, 0},
        {"cuMemsetD16_v2", "cuMemsetD16_v2_ptds", "cuMemsetD16_v2", 0, 0},
        {"cuMemsetD2D16", "cuMemsetD2D16_v2_ptds", "cuMemsetD2D16_v2", 3020, 0},
        {"cuMemsetD2D16_v2", "cuMemsetD2D16_v2_ptds", "cuMemsetD2D16_v2", 0, 0},
        {"cuMemsetD32", "cuMemsetD32_v2_ptds", "cuMemsetD32_v2", 3020, 0},
        {"cuMemsetD32_v2", "cuMemsetD32_v2_ptds", "cuMemsetD32_v2", 0, 0},
        {"cuMemsetD2D32", "cuMemsetD2D32_v2_ptds", "cuMemsetD2D32_v2", 3020, 0},
        {"cuMemsetD2D32_v2", "cuMemsetD2D32_v2_ptds", "cuMemsetD2D32_v2", 0, 0},
        {"cuLaunchKernelEx", "cuLaunchKernelEx_ptsz", "cuLaunchKernelEx", 0, 0}
};

#define HAMI_STREAM_HOOK_COUNT (sizeof hami_stream_hooks / sizeof hami_stream_hooks[0])

static int hami_graph_candidate(const char *symbol) {
    switch (symbol[2]) {
    case 'G': case 'D':
        return 1;
    case 'S':
        if (memcmp(symbol + 2, "Stream", 6) != 0)
            return 1;
        return symbol[8] == 'B' || symbol[8] == 'E';
    default:
        return 0;
    }
}

#define HAMI_STREAM_INDEX_CAPACITY 256

typedef struct {
    const char *name;
    uint64_t mask;
    uint64_t per_thread_mask;
} hami_stream_slot_t;

static hami_stream_slot_t hami_stream_index[HAMI_STREAM_INDEX_CAPACITY];
static int hami_stream_index_ready;

static inline uint32_t hami_stream_hash(const char *s) {
    uint32_t h = 2166136261u;
    while (*s) { h ^= (unsigned char)*s++; h *= 16777619u; }
    return h;
}

static void hami_stream_index_build(void);

static inline uint64_t hami_stream_mask_of(const char *symbol, uint64_t *per_thread_mask) {
    if (!__atomic_load_n(&hami_stream_index_ready, __ATOMIC_ACQUIRE))
        hami_stream_index_build();
    uint32_t h = hami_stream_hash(symbol);
    for (uint32_t p = 0; p < HAMI_STREAM_INDEX_CAPACITY; p++) {
        uint32_t slot = (h + p) & (HAMI_STREAM_INDEX_CAPACITY - 1);
        if (hami_stream_index[slot].mask == 0)
            return 0;
        if (hami_stream_index[slot].name != NULL && strcmp(hami_stream_index[slot].name, symbol) == 0) {
            *per_thread_mask = hami_stream_index[slot].per_thread_mask;
            return hami_stream_index[slot].mask;
        }
    }
    return 0;
}

static void hami_stream_index_build(void) {
    static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&lock);
    if (!hami_stream_index_ready) {
        for (size_t i = 0; i < HAMI_STREAM_HOOK_COUNT; i++) {
            for (int n = 0; n < 2; n++) {
                const char *name = n == 0 ? hami_stream_hooks[i].base
                                          : hami_stream_hooks[i].per_thread;
                uint64_t bit = 1ull << i;
                uint32_t h = hami_stream_hash(name);
                for (uint32_t p = 0; p < HAMI_STREAM_INDEX_CAPACITY; p++) {
                    uint32_t slot = (h + p) & (HAMI_STREAM_INDEX_CAPACITY - 1);
                    if (hami_stream_index[slot].mask == 0) {
                        hami_stream_index[slot].name = name;
                        hami_stream_index[slot].mask = bit;
                        hami_stream_index[slot].per_thread_mask = n == 1 ? bit : 0;
                        break;
                    }
                    if (strcmp(hami_stream_index[slot].name, name) == 0) {
                        hami_stream_index[slot].mask |= bit;
                        if (n == 1) hami_stream_index[slot].per_thread_mask |= bit;
                        break;
                    }
                }
            }
        }
        __atomic_store_n(&hami_stream_index_ready, 1, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&lock);
}

static int resolve_stream_proc(const char *symbol, void **pfn, int version, cuuint64_t flags,
                                CUdriverProcAddressQueryResult *status, int v2, CUresult *result) {

    uint64_t per_thread_mask = 0;
    uint64_t candidates = hami_stream_mask_of(symbol, &per_thread_mask);
    if (candidates == 0)
        return 0;
    for (size_t i = 0; i < HAMI_STREAM_HOOK_COUNT; i++) {
        uint64_t bit = 1ull << i;
        if ((candidates & bit) == 0) continue;
        int named_per_thread = (per_thread_mask & bit) != 0;
        if (!named_per_thread && hami_stream_hooks[i].max_version && version > hami_stream_hooks[i].max_version) continue;
        *result = v2
            ? CUDA_OVERRIDE_CALL(cuda_library_entry, cuGetProcAddress_v2, symbol, pfn, version, flags, status)
            : CUDA_OVERRIDE_CALL(cuda_library_entry, cuGetProcAddress, symbol, pfn, version, flags);
        if (*result == CUDA_SUCCESS && *pfn != NULL &&
            (!v2 || status == NULL || *status == CU_GET_PROC_ADDRESS_SUCCESS)) {
            if (!named_per_thread && version < hami_stream_hooks[i].min_version) return 1;
            const char *name = named_per_thread || (flags & CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM)
                ? hami_stream_hooks[i].per_thread : (hami_stream_hooks[i].legacy != NULL ? hami_stream_hooks[i].legacy : hami_stream_hooks[i].base);
            void *hook = __dlsym_hook_section(NULL, name);
            if (hook != NULL) *pfn = hook;
        }
        return 1;
    }
    return 0;
}

/** Resolve graph and capture hooks only when the native driver supports the requested entry point. */
static int resolve_graph_proc(const char *symbol, void **pfn, int version, cuuint64_t flags,
                              CUdriverProcAddressQueryResult *status, int v2, CUresult *result) {
    if (!hami_graph_candidate(symbol))
        return 0;
    if (strncmp(symbol, "cuGraph", 7) != 0 && strcmp(symbol, "cuStreamBeginCapture") != 0 &&
        strcmp(symbol, "cuStreamEndCapture") != 0 &&
        strcmp(symbol, "cuStreamBeginCapture_ptsz") != 0 &&
        strcmp(symbol, "cuStreamBeginCapture_v2") != 0 &&
        strcmp(symbol, "cuStreamBeginCapture_v2_ptsz") != 0 &&
        strcmp(symbol, "cuStreamEndCapture_ptsz") != 0 &&
        strcmp(symbol, "cuDevicePrimaryCtxReset") != 0 &&
        strcmp(symbol, "cuDevicePrimaryCtxReset_v2") != 0 &&
        strcmp(symbol, "cuGreenCtxDestroy") != 0) return 0;
    *result = v2
        ? CUDA_OVERRIDE_CALL(cuda_library_entry, cuGetProcAddress_v2, symbol, pfn, version, flags, status)
        : CUDA_OVERRIDE_CALL(cuda_library_entry, cuGetProcAddress, symbol, pfn, version, flags);
    if (strcmp(symbol, "cuDevicePrimaryCtxReset") == 0 && version < 11000) return 1;
    if (*result == CUDA_SUCCESS && *pfn != NULL &&
        (!v2 || status == NULL || *status == CU_GET_PROC_ADDRESS_SUCCESS)) {
        void *hook = find_symbols_with_flags(symbol, version, flags);
        if (hook != NULL) *pfn = hook;
    }
    return 1;
}


/** Resolve indirect lookups with native graph availability and stream semantics. */
CUresult _cuGetProcAddress ( const char* symbol, void** pfn, int  cudaVersion, cuuint64_t flags ) {
    LOG_INFO("into _cuGetProcAddress symbol=%s:%d",symbol,cudaVersion);
    CUresult result;
    if (resolve_graph_add_proc(symbol, pfn, cudaVersion, flags, NULL, 0, &result)) return result;
    if (resolve_graph_proc(symbol, pfn, cudaVersion, flags, NULL, 0, &result)) return result;
    if (resolve_stream_proc(symbol, pfn, cudaVersion, flags, NULL, 0, &result)) return result;
    *pfn = find_symbols_in_table_by_cudaversion(symbol, cudaVersion);
    if (*pfn==NULL){
        CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuGetProcAddress,symbol,pfn,cudaVersion,flags);
        return res;
    }else{
        LOG_DEBUG("found symbol %s",symbol);
        return CUDA_SUCCESS;
    }
}

/** Resolve lookups with native graph availability and stream semantics. */
CUresult cuGetProcAddress ( const char* symbol, void** pfn, int  cudaVersion, cuuint64_t flags ) {
    LOG_INFO("into cuGetProcAddress symbol=%s:%d",symbol,cudaVersion);
    CUresult result;
    if (resolve_graph_add_proc(symbol, pfn, cudaVersion, flags, NULL, 0, &result)) return result;
    if (resolve_graph_proc(symbol, pfn, cudaVersion, flags, NULL, 0, &result)) return result;
    if (resolve_stream_proc(symbol, pfn, cudaVersion, flags, NULL, 0, &result)) return result;
    *pfn = find_symbols_in_table_by_cudaversion(symbol, cudaVersion);
    if (strcmp(symbol,"cuGetProcAddress")==0) {
        CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuGetProcAddress,symbol,pfn,cudaVersion,flags); 
        if (res==CUDA_SUCCESS) {
            *pfn=_cuGetProcAddress;
        }
        return res;
    }
    if (*pfn==NULL){
        CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuGetProcAddress,symbol,pfn,cudaVersion,flags);
        return res;
    }else{
        LOG_DEBUG("found symbol %s",symbol);
        return CUDA_SUCCESS;
    }
}

/** Preserve native graph status during indirect versioned lookups. */
CUresult _cuGetProcAddress_v2(const char *symbol, void **pfn, int cudaVersion, cuuint64_t flags, CUdriverProcAddressQueryResult *symbolStatus){
    LOG_INFO("into _cuGetProcAddress_v2 symbol=%s:%d",symbol,cudaVersion);
    CUresult result;
    if (resolve_graph_add_proc(symbol, pfn, cudaVersion, flags, symbolStatus, 1, &result)) return result;
    if (resolve_graph_proc(symbol, pfn, cudaVersion, flags, symbolStatus, 1, &result)) return result;
    if (resolve_stream_proc(symbol, pfn, cudaVersion, flags, symbolStatus, 1, &result)) return result;
    *pfn = find_symbols_in_table_by_cudaversion(symbol, cudaVersion);
    if (*pfn==NULL){
        CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuGetProcAddress_v2,symbol,pfn,cudaVersion,flags,symbolStatus);
        return res;
    }else{
        LOG_DEBUG("found symbol %s",symbol);
        /* The caller reads *symbolStatus after a successful return, so hand it
         * to the driver with a throwaway pfn rather than leaving it untouched.
         * Same shape as cuGetProcAddress_v2 below. */
        void *optr;
        return CUDA_OVERRIDE_CALL(cuda_library_entry, cuGetProcAddress_v2, symbol,
                                  &optr, cudaVersion, flags, symbolStatus);
    }
}

/** Preserve native graph status during versioned lookups. */
CUresult cuGetProcAddress_v2(const char *symbol, void **pfn, int cudaVersion, cuuint64_t flags, CUdriverProcAddressQueryResult *symbolStatus){
    LOG_INFO("into cuGetProcAddress_v2 symbol=%s:%d",symbol,cudaVersion);
    CUresult result;
    if (resolve_graph_add_proc(symbol, pfn, cudaVersion, flags, symbolStatus, 1, &result)) return result;
    if (resolve_graph_proc(symbol, pfn, cudaVersion, flags, symbolStatus, 1, &result)) return result;
    if (resolve_stream_proc(symbol, pfn, cudaVersion, flags, symbolStatus, 1, &result)) return result;
    *pfn = find_symbols_in_table_by_cudaversion(symbol, cudaVersion);
    if (strcmp(symbol,"cuGetProcAddress_v2")==0) {
        CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuGetProcAddress_v2,symbol,pfn,cudaVersion,flags,symbolStatus); 
        if (res==CUDA_SUCCESS) {
            *pfn=_cuGetProcAddress_v2;
        }
        return res;
    }
    if (*pfn==NULL){
        CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuGetProcAddress_v2,symbol,pfn,cudaVersion,flags,symbolStatus);
        return res;
    }else{
        LOG_DEBUG("found symbol %s",symbol);
        void *optr;
        return CUDA_OVERRIDE_CALL(cuda_library_entry,cuGetProcAddress_v2,symbol,&optr,cudaVersion,flags,symbolStatus);
    } 
}
