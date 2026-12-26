#include <stdio.h>
#include <string.h>
#include "include/libcuda_hook.h"
#include "include/libvgpu.h"
#include "include/multi_func_hook.h"
#include "include/utils.h"

/* libvgpu.c defines this; the fallback serves builds without it. */
__attribute__((weak)) void driver_library_opened(void *handle) { (void)handle; }
__attribute__((weak)) void *primary_context_reset_legacy(void *native) { return native; }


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
    {.name = "cuCtxGetDevice_v2"},
    {.name = "cuCtxCreate_v2"},
    {.name = "cuCtxCreate_v3"},
    {.name = "cuCtxCreate_v4"},
    {.name = "cuGreenCtxCreate"},
    {.name = "cuCtxDestroy_v2"},
    {.name = "cuCtxAttach"},
    {.name = "cuCtxDetach"},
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
    {.name = "cuCtxSynchronize_v2"},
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
    {.name = "cuMemcpyAtoD_v2_ptds"},
    {.name = "cuMemcpyDtoA_v2_ptds"},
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
    {.name = "cuLibraryLoadData"},
    {.name = "cuLibraryLoadFromFile"},
    {.name = "cuLibraryUnload"},
    {.name = "cuLibraryGetKernel"},
    {.name = "cuLibraryEnumerateKernels"},
    {.name = "cuKernelGetFunction"},
    {.name = "cuKernelGetAttribute"},
    {.name = "cuOccupancyMaxActiveBlocksPerMultiprocessor"},
    {.name = "cuModuleGetLoadingMode"},
    {.name = "cuLibraryGetKernelCount"},
    {.name = "cuLibraryGetGlobal"},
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
    {.name = "cuStreamBeginCaptureToGraph"},
    {.name = "cuStreamBeginCaptureToGraph_ptsz"},
    {.name = "cuStreamEndCapture"},
    {.name = "cuStreamEndCapture_ptsz"},
    {.name = "cuMemUnmap"},
    {.name = "cuMemRetainAllocationHandle"},
    {.name = "cuMemExportToShareableHandle"},
    {.name = "cuMemImportFromShareableHandle"},
    {.name = "cuMemAllocAsync"},
    {.name = "cuMemAllocAsync_ptsz"},
    {.name = "cuMemFreeAsync"},
    {.name = "cuMemFreeAsync_ptsz"},
    {.name = "cuStreamGetCaptureInfo_v2"},
    {.name = "cuStreamGetCaptureInfo_v3"},
    {.name = "cuGraphNodeGetParams"},
    {.name = "cuGraphKernelNodeGetAttribute"},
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
    {.name = "cuMemGetDefaultMemPool"},
    {.name = "cuMemGetMemPool"},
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
    {.name = "cuGraphNodeSetEnabled"},
    {.name = "cuGraphExecKernelNodeSetParams_v2"},
    {.name = "cuGraphExecKernelNodeSetParams"},
    {.name = "cuGraphExecNodeSetParams"},
    {.name = "cuGraphExecChildGraphNodeSetParams"},
    {.name = "cuGraphDestroy"},

    {.name = "cuGetProcAddress"},
    {.name = "cuGetProcAddress_v2"},
    {.name = "cuArrayGetMemoryRequirements"},
    {.name = "cuMipmappedArrayGetMemoryRequirements"},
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
    if (real_dlsym == NULL) {
        LOG_ERROR("real dlsym not found");
        return;
    }

    table = dlopen(cuda_filename, RTLD_NOW | RTLD_NODELETE);
    if (!table) {
        LOG_WARN("can't find library %s", cuda_filename);
    }
    driver_library_opened(table);

    for (i = 0; i < CUDA_ENTRY_END; i++) {
        LOG_DEBUG("LOADING %s %d", cuda_library_entry[i].name, i);
        cuda_library_entry[i].fn_ptr =
            table != NULL ? real_dlsym(table, cuda_library_entry[i].name) : NULL;
        if (!cuda_library_entry[i].fn_ptr) {
            cuda_library_entry[i].fn_ptr = real_dlsym(RTLD_NEXT, cuda_library_entry[i].name);
            if (!cuda_library_entry[i].fn_ptr){
                LOG_INFO("can't find function %s in %s", cuda_library_entry[i].name,cuda_filename);
                /* Older spellings of these take other arguments; leave the slot empty instead. */
                if (i == OVERRIDE_cuStreamGetCtx_v2 ||
                    i == OVERRIDE_cuCtxGetDevice_v2 || i == OVERRIDE_cuCtxSynchronize_v2 ||
                    i == OVERRIDE_cuGraphAddNode_v2 || i == OVERRIDE_cuGraphAddNode_v3 ||
                    i == OVERRIDE_cuGraphExecUpdate_v2 || i == OVERRIDE_cuGraphExecKernelNodeSetParams_v2 ||
                    i == OVERRIDE_cuCtxCreate_v3 || i == OVERRIDE_cuCtxCreate_v4 ||
                    i == OVERRIDE_cuMemAdvise_v2 || i == OVERRIDE_cuMemPrefetchAsync_v2)
                    continue;
                snprintf(tmpfunc, sizeof(tmpfunc), "%s", cuda_library_entry[i].name);
                while (prior_function(tmpfunc)) {
                    /* libvgpu.so does not link libcuda, so look in the
                     * opened driver first; RTLD_NEXT only sees a driver the
                     * application loaded into the global scope. */
                    cuda_library_entry[i].fn_ptr =
                        table != NULL ? real_dlsym(table, tmpfunc) : NULL;
                    if (!cuda_library_entry[i].fn_ptr)
                        cuda_library_entry[i].fn_ptr = real_dlsym(RTLD_NEXT, tmpfunc);
                    if (cuda_library_entry[i].fn_ptr) {
                        LOG_INFO("found prior function %s",tmpfunc);
                        break;
                    } 
                }
            }
        }
    }
    LOG_INFO("loaded_cuda_libraries");
    if (cuda_library_entry[0].fn_ptr == NULL) {
        LOG_WARN("is NULL");
    }
    if (table != NULL) {
        dlclose(table);
    }
}


struct cuda_procedure {
    const char *name;
    size_t length;
    const char *version_three;
    const char *version_two;
    const char *exact_name;
    uint64_t versions;
    uint64_t streams;
    uint64_t per_thread_streams;
};

static const struct cuda_procedure *lookup_procedure(const char *name);

static void *find_symbols_in_table(const struct cuda_procedure *procedure, const char *symbol, int version) {
    for (uint64_t candidates = procedure->versions; candidates; candidates &= candidates - 1) {
        const CudaFuncMapEntry *entry = &g_func_map[__builtin_ctzll(candidates)];
        if (version >= entry->min_ver && version <= entry->max_ver)
            return __dlsym_hook_section(NULL, entry->real_name);
    }
    if (!procedure->name)
        return NULL;
    /* Skip CUDA graph functions: let them fall through to real driver, except
     * the ones that account graph memory. */
    if (strncmp(symbol, "cuGraph", 7) == 0 &&
        strcmp(symbol, "cuGraphAddMemAllocNode") != 0 &&
        strcmp(symbol, "cuGraphAddMemFreeNode") != 0 &&
        strcmp(symbol, "cuGraphInstantiate") != 0 &&
        strcmp(symbol, "cuGraphInstantiateWithFlags") != 0 &&
        strcmp(symbol, "cuGraphInstantiateWithParams") != 0 &&
        strcmp(symbol, "cuGraphInstantiateWithParams_ptsz") != 0 &&
        strcmp(symbol, "cuGraphLaunch") != 0 &&
        strcmp(symbol, "cuGraphLaunch_ptsz") != 0 &&
        strcmp(symbol, "cuGraphUpload") != 0 &&
        strcmp(symbol, "cuGraphUpload_ptsz") != 0 &&
        strcmp(symbol, "cuGraphExecDestroy") != 0 &&
        strcmp(symbol, "cuGraphExecUpdate") != 0 &&
        strcmp(symbol, "cuGraphExecUpdate_v2") != 0 &&
        strcmp(symbol, "cuGraphExecKernelNodeSetParams") != 0 &&
        strcmp(symbol, "cuGraphNodeSetEnabled") != 0 &&
        strcmp(symbol, "cuGraphExecKernelNodeSetParams_v2") != 0 &&
        strcmp(symbol, "cuGraphExecNodeSetParams") != 0 &&
        strcmp(symbol, "cuGraphExecChildGraphNodeSetParams") != 0 &&
        strcmp(symbol, "cuGraphDestroy") != 0) {
        return NULL;
    }
    void *function;
    if (procedure->version_three && (function = __dlsym_hook_section(NULL, procedure->version_three)))
        return function;
    if (procedure->version_two && (function = __dlsym_hook_section(NULL, procedure->version_two)))
        return function;
    return procedure->exact_name ? __dlsym_hook_section(NULL, procedure->exact_name) : NULL;
}

void *find_symbols_in_table_by_cudaversion(const char *symbol, int version) {
    return find_symbols_in_table(lookup_procedure(symbol), symbol, version);
}

/** Preserve native availability while selecting graph memory hooks and node ABIs. */
static int resolve_graph_add_proc(const char *symbol, void **pfn, int version, cuuint64_t flags,
                                  CUdriverProcAddressQueryResult *status, int v2, CUresult *result) {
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
        if (strcmp(symbol, "cuStreamBeginCaptureToGraph") == 0)
            return __dlsym_hook_section(NULL, "cuStreamBeginCaptureToGraph_ptsz");
    }
    return find_symbols_in_table_by_cudaversion(symbol, cudaVersion);
}

struct stream_hook {
    const char *base, *per_thread, *legacy;
    int min_version, max_version;
};

static const struct stream_hook stream_hooks[] = {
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
        {"cuMemcpyAtoD", "cuMemcpyAtoD_v2_ptds", "cuMemcpyAtoD_v2", 3020, 0},
        {"cuMemcpyAtoD_v2", "cuMemcpyAtoD_v2_ptds", "cuMemcpyAtoD_v2", 0, 0},
        {"cuMemcpyDtoA", "cuMemcpyDtoA_v2_ptds", "cuMemcpyDtoA_v2", 3020, 0},
        {"cuMemcpyDtoA_v2", "cuMemcpyDtoA_v2_ptds", "cuMemcpyDtoA_v2", 0, 0},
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

enum {
    VERSION_COUNT = sizeof g_func_map / sizeof g_func_map[0],
    STREAM_COUNT = sizeof stream_hooks / sizeof stream_hooks[0],
    PROCEDURE_CAPACITY = 1024
};
_Static_assert(VERSION_COUNT <= 64 && STREAM_COUNT <= 64, "procedure rows must fit their masks");
_Static_assert(VERSION_COUNT + 2 * (STREAM_COUNT + CUDA_ENTRY_END) < PROCEDURE_CAPACITY,
               "procedure index needs an empty slot");

static struct cuda_procedure procedures[PROCEDURE_CAPACITY];

static struct cuda_procedure *procedure_slot(const char *name, size_t length) {
    for (uint32_t hash = cuda_symbol_hash(name, length);; ++hash) {
        struct cuda_procedure *slot = &procedures[hash % PROCEDURE_CAPACITY];
        if (!slot->name || (slot->length == length && memcmp(slot->name, name, length) == 0))
            return slot;
    }
}

static struct cuda_procedure *register_procedure(const char *name, size_t length) {
    struct cuda_procedure *slot = procedure_slot(name, length);
    slot->name = name;
    slot->length = length;
    return slot;
}

static void build_procedure_index(void) {
    for (size_t index = 0; index < CUDA_ENTRY_END; ++index) {
        const char *name = cuda_library_entry[index].name;
        size_t length = strlen(name);
        register_procedure(name, length)->exact_name = name;
        const char *suffix = name + length - 3;
        if (strcmp(suffix, "_v3") == 0)
            register_procedure(name, length - 3)->version_three = name;
        if (strcmp(suffix, "_v2") == 0)
            register_procedure(name, length - 3)->version_two = name;
    }
    for (size_t index = 0; index < VERSION_COUNT; ++index) {
        const char *name = g_func_map[index].func_name;
        register_procedure(name, strlen(name))->versions |= UINT64_C(1) << index;
    }
    for (size_t index = 0; index < STREAM_COUNT; ++index) {
        const struct stream_hook *stream = &stream_hooks[index];
        uint64_t bit = UINT64_C(1) << index;
        register_procedure(stream->base, strlen(stream->base))->streams |= bit;
        register_procedure(stream->per_thread, strlen(stream->per_thread))->per_thread_streams |= bit;
    }
}

static const struct cuda_procedure *lookup_procedure(const char *name) {
    static pthread_once_t initialized = PTHREAD_ONCE_INIT;
    pthread_once(&initialized, build_procedure_index);
    return procedure_slot(name, strlen(name));
}

CUresult _cuGetProcAddress(const char *, void **, int, cuuint64_t);
CUresult _cuGetProcAddress_v2(const char *, void **, int, cuuint64_t, CUdriverProcAddressQueryResult *);

static int resolve_indexed_procedure(const char *symbol, void **pfn, int version, cuuint64_t flags,
                                     CUdriverProcAddressQueryResult *status, int v2, CUresult *result) {
    /* A self-lookup requests the four-argument ABI before CUDA 12 and the
     * five-argument ABI from CUDA 12, regardless of which resolver was called. */
    if (strcmp(symbol, "cuGetProcAddress") == 0) {
        *result = v2
            ? CUDA_OVERRIDE_CALL(cuda_library_entry, cuGetProcAddress_v2, symbol, pfn, version, flags, status)
            : CUDA_OVERRIDE_CALL(cuda_library_entry, cuGetProcAddress, symbol, pfn, version, flags);
        if (*result == CUDA_SUCCESS && *pfn != NULL &&
            (!v2 || status == NULL || *status == CU_GET_PROC_ADDRESS_SUCCESS)) {
            *pfn = version < 12000 ? (void *)_cuGetProcAddress : (void *)_cuGetProcAddress_v2;
        }
        return 1;
    }
    const struct cuda_procedure *procedure = lookup_procedure(symbol);
    uint64_t candidates = procedure->streams | procedure->per_thread_streams;
    for (; candidates; candidates &= candidates - 1) {
        size_t index = __builtin_ctzll(candidates);
        const struct stream_hook *stream = &stream_hooks[index];
        int named_per_thread = (procedure->per_thread_streams >> index) & 1;
        if (!named_per_thread && stream->max_version && version > stream->max_version) continue;
        *result = v2
            ? CUDA_OVERRIDE_CALL(cuda_library_entry, cuGetProcAddress_v2, symbol, pfn, version, flags, status)
            : CUDA_OVERRIDE_CALL(cuda_library_entry, cuGetProcAddress, symbol, pfn, version, flags);
        if (*result == CUDA_SUCCESS && *pfn != NULL &&
            (!v2 || status == NULL || *status == CU_GET_PROC_ADDRESS_SUCCESS)) {
            if (!named_per_thread && version < stream->min_version) return 1;
            const char *name = named_per_thread || (flags & CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM)
                ? stream->per_thread : (stream->legacy != NULL ? stream->legacy : stream->base);
            void *hook = __dlsym_hook_section(NULL, name);
            if (hook != NULL) *pfn = hook;
        }
        return 1;
    }
    /* The four-argument resolver normally skips native availability checks.
     * Do not advertise explicit-context hooks on a pre-13 driver. */
    if (!v2 && (strcmp(symbol, "cuCtxGetDevice_v2") == 0 ||
                strcmp(symbol, "cuCtxSynchronize_v2") == 0 ||
                (version >= 13000 && (strcmp(symbol, "cuCtxGetDevice") == 0 ||
                                      strcmp(symbol, "cuCtxSynchronize") == 0)))) {
        *result = CUDA_OVERRIDE_CALL(cuda_library_entry, cuGetProcAddress, symbol, pfn, version, flags);
        if (*result == CUDA_SUCCESS && *pfn != NULL) {
            void *hook = find_symbols_in_table(procedure, symbol, version);
            if (hook != NULL) *pfn = hook;
        }
        return 1;
    }
    *pfn = find_symbols_in_table(procedure, symbol, version);
    return 0;
}

/** Resolve graph and capture hooks only when the native driver supports the requested entry point. */
static int resolve_graph_proc(const char *symbol, void **pfn, int version, cuuint64_t flags,
                              CUdriverProcAddressQueryResult *status, int v2, CUresult *result) {
    if (symbol[0] != 'c' || symbol[1] != 'u' ||
        (symbol[2] != 'G' && symbol[2] != 'D' &&
         (strncmp(symbol + 2, "Stream", 6) != 0 || (symbol[8] != 'B' && symbol[8] != 'E'))))
        return 0;
    if (resolve_graph_add_proc(symbol, pfn, version, flags, status, v2, result))
        return 1;
    if (strncmp(symbol, "cuGraph", 7) != 0 && strcmp(symbol, "cuStreamBeginCapture") != 0 &&
        strcmp(symbol, "cuStreamEndCapture") != 0 &&
        strcmp(symbol, "cuStreamBeginCapture_ptsz") != 0 &&
        strcmp(symbol, "cuStreamBeginCapture_v2") != 0 &&
        strcmp(symbol, "cuStreamBeginCapture_v2_ptsz") != 0 &&
        strcmp(symbol, "cuStreamBeginCaptureToGraph") != 0 &&
        strcmp(symbol, "cuStreamBeginCaptureToGraph_ptsz") != 0 &&
        strcmp(symbol, "cuStreamEndCapture_ptsz") != 0 &&
        strcmp(symbol, "cuDevicePrimaryCtxReset") != 0 &&
        strcmp(symbol, "cuDevicePrimaryCtxReset_v2") != 0 &&
        strcmp(symbol, "cuGreenCtxDestroy") != 0) return 0;
    *result = v2
        ? CUDA_OVERRIDE_CALL(cuda_library_entry, cuGetProcAddress_v2, symbol, pfn, version, flags, status)
        : CUDA_OVERRIDE_CALL(cuda_library_entry, cuGetProcAddress, symbol, pfn, version, flags);
    if (strcmp(symbol, "cuDevicePrimaryCtxReset") == 0 && version < 11000) {
        /* Keep the legacy entry point the caller asked for, behind the same
         * cleanup as cuDevicePrimaryCtxReset_v2. */
        if (*result == CUDA_SUCCESS && *pfn != NULL &&
            (!v2 || status == NULL || *status == CU_GET_PROC_ADDRESS_SUCCESS))
            *pfn = primary_context_reset_legacy(*pfn);
        return 1;
    }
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
    if (resolve_graph_proc(symbol, pfn, cudaVersion, flags, NULL, 0, &result)) return result;
    if (resolve_indexed_procedure(symbol, pfn, cudaVersion, flags, NULL, 0, &result)) return result;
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
    if (resolve_graph_proc(symbol, pfn, cudaVersion, flags, NULL, 0, &result)) return result;
    if (resolve_indexed_procedure(symbol, pfn, cudaVersion, flags, NULL, 0, &result)) return result;
    if (*pfn==NULL){
        CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuGetProcAddress,symbol,pfn,cudaVersion,flags);
        return res;
    }else{
        LOG_DEBUG("found symbol %s",symbol);
        return CUDA_SUCCESS;
    }
}

/* A successful driver query can still report an unavailable symbol via a
 * NULL pointer. Only substitute the hook when the driver found an entry. */
static CUresult finish_lookup_v2(const char *symbol, void **pfn, int version, cuuint64_t flags,
                                 CUdriverProcAddressQueryResult *status) {
    void *hook = *pfn;
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuGetProcAddress_v2, symbol, pfn, version, flags, status);
    if (hook && res == CUDA_SUCCESS && *pfn && (!status || *status == CU_GET_PROC_ADDRESS_SUCCESS))
        *pfn = hook;
    return res;
}

/** Preserve native graph status during indirect versioned lookups. */
CUresult _cuGetProcAddress_v2(const char *symbol, void **pfn, int cudaVersion, cuuint64_t flags, CUdriverProcAddressQueryResult *symbolStatus){
    LOG_INFO("into _cuGetProcAddress_v2 symbol=%s:%d",symbol,cudaVersion);
    CUresult result;
    if (resolve_graph_proc(symbol, pfn, cudaVersion, flags, symbolStatus, 1, &result)) return result;
    if (resolve_indexed_procedure(symbol, pfn, cudaVersion, flags, symbolStatus, 1, &result)) return result;
    return finish_lookup_v2(symbol, pfn, cudaVersion, flags, symbolStatus);
}

/** Preserve native graph status during versioned lookups. */
CUresult cuGetProcAddress_v2(const char *symbol, void **pfn, int cudaVersion, cuuint64_t flags, CUdriverProcAddressQueryResult *symbolStatus){
    LOG_INFO("into cuGetProcAddress_v2 symbol=%s:%d",symbol,cudaVersion);
    CUresult result;
    if (resolve_graph_proc(symbol, pfn, cudaVersion, flags, symbolStatus, 1, &result)) return result;
    if (resolve_indexed_procedure(symbol, pfn, cudaVersion, flags, symbolStatus, 1, &result)) return result;
    if (strcmp(symbol,"cuGetProcAddress_v2")==0) {
        CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuGetProcAddress_v2,symbol,pfn,cudaVersion,flags,symbolStatus); 
        if (res == CUDA_SUCCESS && *pfn != NULL &&
            (symbolStatus == NULL || *symbolStatus == CU_GET_PROC_ADDRESS_SUCCESS)) {
            *pfn=_cuGetProcAddress_v2;
        }
        return res;
    }
    return finish_lookup_v2(symbol, pfn, cudaVersion, flags, symbolStatus);
}
