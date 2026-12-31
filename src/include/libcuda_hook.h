#ifndef __LIBCUDA_HOOK_H__
#define __LIBCUDA_HOOK_H__

#include <inttypes.h>
#include <limits.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <dlfcn.h>
#define NVML_NO_UNVERSIONED_FUNC_DEFS
#include <cuda.h>
#if CUDA_VERSION < 13000
CUresult CUDAAPI cuCtxGetDevice_v2(CUdevice *device, CUcontext ctx);
CUresult CUDAAPI cuCtxSynchronize_v2(CUcontext ctx);
#endif
#include <pthread.h>
#include "include/log_utils.h"

typedef struct {
  void *fn_ptr;
  char *name;
} cuda_entry_t;

#define FILENAME_MAX 4096


typedef CUresult (*cuda_sym_t)();

#define CUDA_OVERRIDE_ENUM(x) OVERRIDE_##x

/* Atomic, because another thread can still be loading the table. */
#define CUDA_FIND_ENTRY(table, sym) __atomic_load_n(&(table)[CUDA_OVERRIDE_ENUM(sym)].fn_ptr, __ATOMIC_ACQUIRE)

#define CUDA_OVERRIDE_CALL(table, sym, ...)                                    \
  ({    \
    LOG_DEBUG("Hijacking %s", #sym);                                           \
    cuda_sym_t _entry = (cuda_sym_t)CUDA_FIND_ENTRY(table, sym);               \
    if (_entry == NULL) {                                                      \
      LOG_ERROR("Hijack failed: %s is NULL", #sym);                            \
    }                                                                          \
    _entry(__VA_ARGS__);                                                       \
  })

typedef enum {
    /* cuInit Part */
    CUDA_OVERRIDE_ENUM(cuInit),
    /* cuDevice Part */
    CUDA_OVERRIDE_ENUM(cuDeviceGetAttribute),
    CUDA_OVERRIDE_ENUM(cuDeviceGet),
    CUDA_OVERRIDE_ENUM(cuDeviceGetCount),
    CUDA_OVERRIDE_ENUM(cuDeviceGetName),
    CUDA_OVERRIDE_ENUM(cuDeviceCanAccessPeer),
    CUDA_OVERRIDE_ENUM(cuDeviceGetP2PAttribute),
    CUDA_OVERRIDE_ENUM(cuDeviceGetByPCIBusId),
    CUDA_OVERRIDE_ENUM(cuDeviceGetPCIBusId),
    CUDA_OVERRIDE_ENUM(cuDeviceGetUuid),
    CUDA_OVERRIDE_ENUM(cuDeviceGetUuid_v2),
    CUDA_OVERRIDE_ENUM(cuDeviceGetDefaultMemPool),
    CUDA_OVERRIDE_ENUM(cuDeviceGetLuid),
    CUDA_OVERRIDE_ENUM(cuDeviceGetMemPool),
    CUDA_OVERRIDE_ENUM(cuDeviceTotalMem_v2),
    CUDA_OVERRIDE_ENUM(cuDriverGetVersion),
    CUDA_OVERRIDE_ENUM(cuDeviceGetTexture1DLinearMaxWidth),
    CUDA_OVERRIDE_ENUM(cuDeviceSetMemPool),
    CUDA_OVERRIDE_ENUM(cuFlushGPUDirectRDMAWrites),

    /* cuContext Part */
    CUDA_OVERRIDE_ENUM(cuDevicePrimaryCtxGetState),
    CUDA_OVERRIDE_ENUM(cuDevicePrimaryCtxRetain),
    CUDA_OVERRIDE_ENUM(cuDevicePrimaryCtxSetFlags_v2),
    CUDA_OVERRIDE_ENUM(cuDevicePrimaryCtxRelease_v2),
    CUDA_OVERRIDE_ENUM(cuDevicePrimaryCtxRelease),
    CUDA_OVERRIDE_ENUM(cuCtxGetDevice),
    CUDA_OVERRIDE_ENUM(cuCtxGetDevice_v2),
    CUDA_OVERRIDE_ENUM(cuCtxCreate_v2),
    CUDA_OVERRIDE_ENUM(cuCtxCreate_v3),
    CUDA_OVERRIDE_ENUM(cuCtxCreate_v4),
    CUDA_OVERRIDE_ENUM(cuGreenCtxCreate),
    CUDA_OVERRIDE_ENUM(cuCtxDestroy_v2),
    CUDA_OVERRIDE_ENUM(cuCtxDestroy),
    CUDA_OVERRIDE_ENUM(cuCtxAttach),
    CUDA_OVERRIDE_ENUM(cuCtxDetach),
    CUDA_OVERRIDE_ENUM(cuCtxGetApiVersion),
    CUDA_OVERRIDE_ENUM(cuCtxGetCacheConfig),
    CUDA_OVERRIDE_ENUM(cuCtxGetCurrent),
    CUDA_OVERRIDE_ENUM(cuCtxGetFlags),
    CUDA_OVERRIDE_ENUM(cuCtxGetLimit),
    CUDA_OVERRIDE_ENUM(cuCtxGetSharedMemConfig),
    CUDA_OVERRIDE_ENUM(cuCtxGetStreamPriorityRange),
    CUDA_OVERRIDE_ENUM(cuCtxPopCurrent_v2),
    CUDA_OVERRIDE_ENUM(cuCtxPushCurrent_v2),
    CUDA_OVERRIDE_ENUM(cuCtxSetCacheConfig),
    CUDA_OVERRIDE_ENUM(cuCtxSetCurrent),
    CUDA_OVERRIDE_ENUM(cuCtxSetLimit),
    CUDA_OVERRIDE_ENUM(cuCtxSetSharedMemConfig),
    CUDA_OVERRIDE_ENUM(cuCtxSynchronize),
    CUDA_OVERRIDE_ENUM(cuCtxSynchronize_v2),
    CUDA_OVERRIDE_ENUM(cuGetExportTable),

    /* cuStream Part */
    CUDA_OVERRIDE_ENUM(cuStreamCreate),
    CUDA_OVERRIDE_ENUM(cuStreamDestroy_v2),
    CUDA_OVERRIDE_ENUM(cuStreamSynchronize),
    CUDA_OVERRIDE_ENUM(cuStreamSynchronize_ptsz),
    /* cuMemory Part */
    CUDA_OVERRIDE_ENUM(cuArray3DCreate_v2),
    CUDA_OVERRIDE_ENUM(cuArrayCreate_v2),
    CUDA_OVERRIDE_ENUM(cuArrayDestroy),
    CUDA_OVERRIDE_ENUM(cuMemAlloc_v2),
    CUDA_OVERRIDE_ENUM(cuMemAllocHost_v2),
    CUDA_OVERRIDE_ENUM(cuMemAllocManaged),
    CUDA_OVERRIDE_ENUM(cuMemAllocPitch_v2),
    CUDA_OVERRIDE_ENUM(cuMemFree_v2),
    CUDA_OVERRIDE_ENUM(cuMemFreeHost),
    CUDA_OVERRIDE_ENUM(cuMemHostAlloc),
    CUDA_OVERRIDE_ENUM(cuMemHostRegister_v2),
    CUDA_OVERRIDE_ENUM(cuMemHostUnregister),
    CUDA_OVERRIDE_ENUM(cuMemcpyDtoH_v2),
    CUDA_OVERRIDE_ENUM(cuMemcpyHtoD_v2),
    CUDA_OVERRIDE_ENUM(cuMipmappedArrayCreate),
    CUDA_OVERRIDE_ENUM(cuMipmappedArrayDestroy),
    CUDA_OVERRIDE_ENUM(cuDeviceGetGraphMemAttribute),
    CUDA_OVERRIDE_ENUM(cuThreadExchangeStreamCaptureMode),
    CUDA_OVERRIDE_ENUM(cuDeviceGraphMemTrim),
    CUDA_OVERRIDE_ENUM(cuDevicePrimaryCtxReset_v2),
    CUDA_OVERRIDE_ENUM(cuDevicePrimaryCtxReset),
    CUDA_OVERRIDE_ENUM(cuCtxGetId),
    CUDA_OVERRIDE_ENUM(cuEventRecord),
    CUDA_OVERRIDE_ENUM(cuEventQuery),
    CUDA_OVERRIDE_ENUM(cuEventSynchronize),
    CUDA_OVERRIDE_ENUM(cuStreamGetId),
    CUDA_OVERRIDE_ENUM(cuStreamGetCtx),
    CUDA_OVERRIDE_ENUM(cuStreamGetCtx_v2),
    CUDA_OVERRIDE_ENUM(cuStreamGetDevice),
    CUDA_OVERRIDE_ENUM(cuGreenCtxDestroy),
    CUDA_OVERRIDE_ENUM(cuCtxFromGreenCtx),
    CUDA_OVERRIDE_ENUM(cuStreamBeginCapture),
    CUDA_OVERRIDE_ENUM(cuStreamBeginCapture_ptsz),
    CUDA_OVERRIDE_ENUM(cuMemGetInfo_v2),
    CUDA_OVERRIDE_ENUM(cuMemcpy),
    CUDA_OVERRIDE_ENUM(cuPointerGetAttribute),
    CUDA_OVERRIDE_ENUM(cuPointerGetAttributes),
    CUDA_OVERRIDE_ENUM(cuPointerSetAttribute),
    CUDA_OVERRIDE_ENUM(cuIpcCloseMemHandle),
    CUDA_OVERRIDE_ENUM(cuIpcGetMemHandle),
    CUDA_OVERRIDE_ENUM(cuIpcOpenMemHandle_v2),
    CUDA_OVERRIDE_ENUM(cuMemGetAddressRange_v2),
    CUDA_OVERRIDE_ENUM(cuMemcpyAsync),
    CUDA_OVERRIDE_ENUM(cuMemcpyAsync_ptsz),
    CUDA_OVERRIDE_ENUM(cuMemcpyHtoDAsync_v2_ptsz),
    CUDA_OVERRIDE_ENUM(cuMemcpyDtoHAsync_v2_ptsz),
    CUDA_OVERRIDE_ENUM(cuMemcpyDtoDAsync_v2_ptsz),
    CUDA_OVERRIDE_ENUM(cuMemsetD8Async_ptsz),
    CUDA_OVERRIDE_ENUM(cuMemsetD2D8Async_ptsz),
    CUDA_OVERRIDE_ENUM(cuMemsetD16Async_ptsz),
    CUDA_OVERRIDE_ENUM(cuMemsetD2D16Async_ptsz),
    CUDA_OVERRIDE_ENUM(cuMemsetD32Async_ptsz),
    CUDA_OVERRIDE_ENUM(cuMemsetD2D32Async_ptsz),
    CUDA_OVERRIDE_ENUM(cuLaunchKernel_ptsz),
    CUDA_OVERRIDE_ENUM(cuMemcpy2DAsync_v2_ptsz),
    CUDA_OVERRIDE_ENUM(cuMemcpy3DAsync_v2_ptsz),
    CUDA_OVERRIDE_ENUM(cuMemcpy3DPeerAsync_ptsz),
    CUDA_OVERRIDE_ENUM(cuMemcpyPeerAsync_ptsz),
    CUDA_OVERRIDE_ENUM(cuMemPrefetchAsync_ptsz),
    CUDA_OVERRIDE_ENUM(cuMemPrefetchAsync_v2_ptsz),
    CUDA_OVERRIDE_ENUM(cuLaunchCooperativeKernel_ptsz),
    CUDA_OVERRIDE_ENUM(cuMemcpy_ptds),
    CUDA_OVERRIDE_ENUM(cuMemcpyHtoD_v2_ptds),
    CUDA_OVERRIDE_ENUM(cuMemcpyDtoH_v2_ptds),
    CUDA_OVERRIDE_ENUM(cuMemcpyDtoD_v2_ptds),
    CUDA_OVERRIDE_ENUM(cuMemcpyAtoD_v2_ptds),
    CUDA_OVERRIDE_ENUM(cuMemcpyDtoA_v2_ptds),
    CUDA_OVERRIDE_ENUM(cuMemcpyPeer_ptds),
    CUDA_OVERRIDE_ENUM(cuMemcpy2D_v2_ptds),
    CUDA_OVERRIDE_ENUM(cuMemcpy2DUnaligned_v2_ptds),
    CUDA_OVERRIDE_ENUM(cuMemcpy3D_v2_ptds),
    CUDA_OVERRIDE_ENUM(cuMemcpy3DPeer_ptds),
    CUDA_OVERRIDE_ENUM(cuMemsetD8_v2_ptds),
    CUDA_OVERRIDE_ENUM(cuMemsetD2D8_v2_ptds),
    CUDA_OVERRIDE_ENUM(cuMemsetD16_v2_ptds),
    CUDA_OVERRIDE_ENUM(cuMemsetD2D16_v2_ptds),
    CUDA_OVERRIDE_ENUM(cuMemsetD32_v2_ptds),
    CUDA_OVERRIDE_ENUM(cuMemsetD2D32_v2_ptds),
    CUDA_OVERRIDE_ENUM(cuLaunchKernelEx_ptsz),
    CUDA_OVERRIDE_ENUM(cuMemcpyAtoD_v2),
    CUDA_OVERRIDE_ENUM(cuMemcpyDtoA_v2),
    CUDA_OVERRIDE_ENUM(cuMemcpyDtoD_v2),
    CUDA_OVERRIDE_ENUM(cuMemcpyDtoDAsync_v2),
    CUDA_OVERRIDE_ENUM(cuMemcpyDtoHAsync_v2),
    CUDA_OVERRIDE_ENUM(cuMemcpyHtoDAsync_v2),
    CUDA_OVERRIDE_ENUM(cuMemcpyPeer),
    CUDA_OVERRIDE_ENUM(cuMemcpyPeerAsync),
    CUDA_OVERRIDE_ENUM(cuMemsetD16_v2),
    CUDA_OVERRIDE_ENUM(cuMemsetD16Async),
    CUDA_OVERRIDE_ENUM(cuMemsetD2D16_v2),
    CUDA_OVERRIDE_ENUM(cuMemsetD2D16Async),
    CUDA_OVERRIDE_ENUM(cuMemsetD2D32_v2),
    CUDA_OVERRIDE_ENUM(cuMemsetD2D32Async),
    CUDA_OVERRIDE_ENUM(cuMemsetD2D8_v2),
    CUDA_OVERRIDE_ENUM(cuMemsetD2D8Async),
    CUDA_OVERRIDE_ENUM(cuMemsetD32_v2),
    CUDA_OVERRIDE_ENUM(cuMemsetD32Async),
    CUDA_OVERRIDE_ENUM(cuMemsetD8_v2),
    CUDA_OVERRIDE_ENUM(cuMemsetD8Async),
    CUDA_OVERRIDE_ENUM(cuMemAdvise),
    CUDA_OVERRIDE_ENUM(cuMemAdvise_v2),
    CUDA_OVERRIDE_ENUM(cuFuncSetCacheConfig),
    CUDA_OVERRIDE_ENUM(cuFuncSetSharedMemConfig),
    CUDA_OVERRIDE_ENUM(cuFuncGetAttribute),
    CUDA_OVERRIDE_ENUM(cuFuncSetAttribute),
    CUDA_OVERRIDE_ENUM(cuLaunchKernel),
    CUDA_OVERRIDE_ENUM(cuLaunchKernelEx),
    CUDA_OVERRIDE_ENUM(cuLaunchCooperativeKernel),
    /* cuEvent Part */
    CUDA_OVERRIDE_ENUM(cuEventCreate),
    CUDA_OVERRIDE_ENUM(cuEventDestroy_v2),
    CUDA_OVERRIDE_ENUM(cuModuleLoad),
    CUDA_OVERRIDE_ENUM(cuModuleLoadData),
    CUDA_OVERRIDE_ENUM(cuModuleLoadDataEx),
    CUDA_OVERRIDE_ENUM(cuModuleLoadFatBinary),
    CUDA_OVERRIDE_ENUM(cuModuleGetFunction),
    CUDA_OVERRIDE_ENUM(cuModuleUnload),
    CUDA_OVERRIDE_ENUM(cuModuleGetGlobal_v2),
    CUDA_OVERRIDE_ENUM(cuModuleGetTexRef),
    CUDA_OVERRIDE_ENUM(cuModuleGetSurfRef),
    CUDA_OVERRIDE_ENUM(cuLibraryLoadData),
    CUDA_OVERRIDE_ENUM(cuLibraryLoadFromFile),
    CUDA_OVERRIDE_ENUM(cuLibraryUnload),
    CUDA_OVERRIDE_ENUM(cuLibraryGetKernel),
    CUDA_OVERRIDE_ENUM(cuLibraryEnumerateKernels),
    CUDA_OVERRIDE_ENUM(cuKernelGetFunction),
    CUDA_OVERRIDE_ENUM(cuKernelGetAttribute),
    CUDA_OVERRIDE_ENUM(cuOccupancyMaxActiveBlocksPerMultiprocessor),
    CUDA_OVERRIDE_ENUM(cuModuleGetLoadingMode),
    CUDA_OVERRIDE_ENUM(cuLibraryGetKernelCount),
    CUDA_OVERRIDE_ENUM(cuLibraryGetGlobal),
    CUDA_OVERRIDE_ENUM(cuLinkAddData_v2),
    CUDA_OVERRIDE_ENUM(cuLinkCreate_v2),
    CUDA_OVERRIDE_ENUM(cuLinkAddFile_v2),
    CUDA_OVERRIDE_ENUM(cuLinkComplete),
    CUDA_OVERRIDE_ENUM(cuLinkDestroy),

    /* Virtual Memory Part */
    CUDA_OVERRIDE_ENUM(cuMemAddressReserve),
    CUDA_OVERRIDE_ENUM(cuMemCreate),
    CUDA_OVERRIDE_ENUM(cuMemRelease),
    CUDA_OVERRIDE_ENUM(cuMemMap),
    CUDA_OVERRIDE_ENUM(cuStreamBeginCapture_v2),
    CUDA_OVERRIDE_ENUM(cuStreamBeginCaptureToGraph),
    CUDA_OVERRIDE_ENUM(cuStreamBeginCaptureToGraph_ptsz),
    CUDA_OVERRIDE_ENUM(cuStreamEndCapture),
    CUDA_OVERRIDE_ENUM(cuStreamEndCapture_ptsz),
    CUDA_OVERRIDE_ENUM(cuMemUnmap),
    CUDA_OVERRIDE_ENUM(cuMemRetainAllocationHandle),
    CUDA_OVERRIDE_ENUM(cuMemExportToShareableHandle),
    CUDA_OVERRIDE_ENUM(cuMemImportFromShareableHandle),
    CUDA_OVERRIDE_ENUM(cuMemAllocAsync),
    CUDA_OVERRIDE_ENUM(cuMemAllocAsync_ptsz),
    CUDA_OVERRIDE_ENUM(cuMemFreeAsync),
    CUDA_OVERRIDE_ENUM(cuMemFreeAsync_ptsz),
    CUDA_OVERRIDE_ENUM(cuStreamGetCaptureInfo_v2),
    CUDA_OVERRIDE_ENUM(cuStreamGetCaptureInfo_v3),
    CUDA_OVERRIDE_ENUM(cuGraphNodeGetParams),
    CUDA_OVERRIDE_ENUM(cuGraphKernelNodeGetAttribute),
    CUDA_OVERRIDE_ENUM(cuGraphAddMemAllocNode),
    CUDA_OVERRIDE_ENUM(cuGraphAddNode),
    CUDA_OVERRIDE_ENUM(cuGraphAddNode_v2),
    CUDA_OVERRIDE_ENUM(cuGraphAddNode_v3),
    CUDA_OVERRIDE_ENUM(cuGraphAddMemFreeNode),
    /* memory APIs */
    CUDA_OVERRIDE_ENUM(cuMemHostGetDevicePointer_v2),
    CUDA_OVERRIDE_ENUM(cuMemHostGetFlags),
    CUDA_OVERRIDE_ENUM(cuMemPoolTrimTo),
    CUDA_OVERRIDE_ENUM(cuMemPoolSetAttribute),
    CUDA_OVERRIDE_ENUM(cuMemPoolGetAttribute),
    CUDA_OVERRIDE_ENUM(cuMemPoolSetAccess),
    CUDA_OVERRIDE_ENUM(cuMemPoolGetAccess),
    CUDA_OVERRIDE_ENUM(cuMemPoolCreate),
    CUDA_OVERRIDE_ENUM(cuMemPoolDestroy),
    CUDA_OVERRIDE_ENUM(cuMemGetDefaultMemPool),
    CUDA_OVERRIDE_ENUM(cuMemGetMemPool),
    CUDA_OVERRIDE_ENUM(cuMemAllocFromPoolAsync),
    CUDA_OVERRIDE_ENUM(cuMemAllocFromPoolAsync_ptsz),
    CUDA_OVERRIDE_ENUM(cuMemPoolExportToShareableHandle),
    CUDA_OVERRIDE_ENUM(cuMemPoolImportFromShareableHandle),
    CUDA_OVERRIDE_ENUM(cuMemPoolExportPointer),
    CUDA_OVERRIDE_ENUM(cuMemPoolImportPointer),
    CUDA_OVERRIDE_ENUM(cuMemcpy2D_v2),
    CUDA_OVERRIDE_ENUM(cuMemcpy2DUnaligned_v2),
    CUDA_OVERRIDE_ENUM(cuMemcpy2DAsync_v2),
    CUDA_OVERRIDE_ENUM(cuMemcpy3D_v2),
    CUDA_OVERRIDE_ENUM(cuMemcpy3DAsync_v2),
    CUDA_OVERRIDE_ENUM(cuMemcpy3DPeer),
    CUDA_OVERRIDE_ENUM(cuMemcpy3DPeerAsync),
    CUDA_OVERRIDE_ENUM(cuMemPrefetchAsync),
    CUDA_OVERRIDE_ENUM(cuMemPrefetchAsync_v2),
    CUDA_OVERRIDE_ENUM(cuMemRangeGetAttribute),
    CUDA_OVERRIDE_ENUM(cuMemRangeGetAttributes),
    /* cuda 11.7 external resource management */
    CUDA_OVERRIDE_ENUM(cuImportExternalMemory),
    CUDA_OVERRIDE_ENUM(cuExternalMemoryGetMappedBuffer),
    CUDA_OVERRIDE_ENUM(cuExternalMemoryGetMappedMipmappedArray),
    CUDA_OVERRIDE_ENUM(cuDestroyExternalMemory),
    CUDA_OVERRIDE_ENUM(cuImportExternalSemaphore),
    CUDA_OVERRIDE_ENUM(cuSignalExternalSemaphoresAsync),
    CUDA_OVERRIDE_ENUM(cuWaitExternalSemaphoresAsync),
    CUDA_OVERRIDE_ENUM(cuDestroyExternalSemaphore),
    /* cuda graph part */
    CUDA_OVERRIDE_ENUM(cuGraphCreate),
    CUDA_OVERRIDE_ENUM(cuGraphAddKernelNode_v2),
    CUDA_OVERRIDE_ENUM(cuGraphKernelNodeGetParams_v2),
    CUDA_OVERRIDE_ENUM(cuGraphKernelNodeSetParams_v2),
    CUDA_OVERRIDE_ENUM(cuGraphAddMemcpyNode),
    CUDA_OVERRIDE_ENUM(cuGraphMemcpyNodeGetParams),
    CUDA_OVERRIDE_ENUM(cuGraphMemcpyNodeSetParams),
    CUDA_OVERRIDE_ENUM(cuGraphAddMemsetNode),
    CUDA_OVERRIDE_ENUM(cuGraphMemsetNodeGetParams),
    CUDA_OVERRIDE_ENUM(cuGraphMemsetNodeSetParams),
    CUDA_OVERRIDE_ENUM(cuGraphAddHostNode),
    CUDA_OVERRIDE_ENUM(cuGraphHostNodeGetParams),
    CUDA_OVERRIDE_ENUM(cuGraphHostNodeSetParams),
    CUDA_OVERRIDE_ENUM(cuGraphAddChildGraphNode),
    CUDA_OVERRIDE_ENUM(cuGraphChildGraphNodeGetGraph),
    CUDA_OVERRIDE_ENUM(cuGraphAddEmptyNode),
    CUDA_OVERRIDE_ENUM(cuGraphAddEventRecordNode),
    CUDA_OVERRIDE_ENUM(cuGraphEventRecordNodeGetEvent),
    CUDA_OVERRIDE_ENUM(cuGraphEventRecordNodeSetEvent),
    CUDA_OVERRIDE_ENUM(cuGraphAddEventWaitNode),
    CUDA_OVERRIDE_ENUM(cuGraphEventWaitNodeGetEvent),
    CUDA_OVERRIDE_ENUM(cuGraphEventWaitNodeSetEvent),
    CUDA_OVERRIDE_ENUM(cuGraphAddExternalSemaphoresSignalNode),
    CUDA_OVERRIDE_ENUM(cuGraphExternalSemaphoresSignalNodeGetParams),
    CUDA_OVERRIDE_ENUM(cuGraphExternalSemaphoresSignalNodeSetParams),
    CUDA_OVERRIDE_ENUM(cuGraphAddExternalSemaphoresWaitNode),
    CUDA_OVERRIDE_ENUM(cuGraphExternalSemaphoresWaitNodeGetParams),
    CUDA_OVERRIDE_ENUM(cuGraphExternalSemaphoresWaitNodeSetParams),
    CUDA_OVERRIDE_ENUM(cuGraphExecExternalSemaphoresSignalNodeSetParams),
    CUDA_OVERRIDE_ENUM(cuGraphExecExternalSemaphoresWaitNodeSetParams),
    CUDA_OVERRIDE_ENUM(cuGraphClone),
    CUDA_OVERRIDE_ENUM(cuGraphNodeFindInClone),
    CUDA_OVERRIDE_ENUM(cuGraphNodeGetType),
    CUDA_OVERRIDE_ENUM(cuGraphMemFreeNodeGetParams),
    CUDA_OVERRIDE_ENUM(cuGraphGetNodes),
    CUDA_OVERRIDE_ENUM(cuGraphGetRootNodes),
    CUDA_OVERRIDE_ENUM(cuGraphGetEdges),
    CUDA_OVERRIDE_ENUM(cuGraphGetEdges_v2),
    CUDA_OVERRIDE_ENUM(cuGraphNodeGetDependencies),
    CUDA_OVERRIDE_ENUM(cuGraphNodeGetDependencies_v2),
    CUDA_OVERRIDE_ENUM(cuGraphNodeGetDependentNodes),
    CUDA_OVERRIDE_ENUM(cuGraphNodeGetDependentNodes_v2),
    CUDA_OVERRIDE_ENUM(cuGraphAddDependencies),
    CUDA_OVERRIDE_ENUM(cuGraphAddDependencies_v2),
    CUDA_OVERRIDE_ENUM(cuGraphRemoveDependencies),
    CUDA_OVERRIDE_ENUM(cuGraphRemoveDependencies_v2),
    CUDA_OVERRIDE_ENUM(cuGraphDestroyNode),
    CUDA_OVERRIDE_ENUM(cuGraphInstantiate),
    CUDA_OVERRIDE_ENUM(cuGraphInstantiate_v2),
    CUDA_OVERRIDE_ENUM(cuGraphInstantiateWithFlags),
    CUDA_OVERRIDE_ENUM(cuGraphInstantiateWithParams),
    CUDA_OVERRIDE_ENUM(cuGraphInstantiateWithParams_ptsz),
    CUDA_OVERRIDE_ENUM(cuGraphUpload),
    CUDA_OVERRIDE_ENUM(cuGraphUpload_ptsz),
    CUDA_OVERRIDE_ENUM(cuGraphLaunch),
    CUDA_OVERRIDE_ENUM(cuGraphLaunch_ptsz),
    CUDA_OVERRIDE_ENUM(cuStreamBeginCapture_v2_ptsz),
    CUDA_OVERRIDE_ENUM(cuGraphExecDestroy),
    CUDA_OVERRIDE_ENUM(cuGraphExecUpdate_v2),
    CUDA_OVERRIDE_ENUM(cuGraphExecUpdate),
    CUDA_OVERRIDE_ENUM(cuGraphNodeSetEnabled),
    CUDA_OVERRIDE_ENUM(cuGraphExecKernelNodeSetParams_v2),
    CUDA_OVERRIDE_ENUM(cuGraphExecKernelNodeSetParams),
    CUDA_OVERRIDE_ENUM(cuGraphExecNodeSetParams),
    CUDA_OVERRIDE_ENUM(cuGraphExecChildGraphNodeSetParams),
    CUDA_OVERRIDE_ENUM(cuGraphDestroy),

    CUDA_OVERRIDE_ENUM(cuGetProcAddress),
    CUDA_OVERRIDE_ENUM(cuGetProcAddress_v2),
    CUDA_OVERRIDE_ENUM(cuArrayGetMemoryRequirements),
    CUDA_OVERRIDE_ENUM(cuMipmappedArrayGetMemoryRequirements),
    CUDA_ENTRY_END
}cuda_override_enum_t;

extern cuda_entry_t cuda_library_entry[];

CUresult cuMemAllocAsync_ptsz(CUdeviceptr *dptr, size_t bytesize, CUstream stream);
CUresult cuMemAllocFromPoolAsync_ptsz(CUdeviceptr *dptr, size_t bytesize, CUmemoryPool pool, CUstream stream);
CUresult cuMemFreeAsync_ptsz(CUdeviceptr dptr, CUstream stream);
CUresult cuMemcpyAsync_ptsz(CUdeviceptr dst, CUdeviceptr src, size_t size, CUstream stream);
CUresult cuStreamSynchronize_ptsz(CUstream stream);

CUresult cuGraphInstantiateWithParams_ptsz(CUgraphExec *exec, CUgraph graph, CUDA_GRAPH_INSTANTIATE_PARAMS *params);
CUresult cuGraphUpload_ptsz(CUgraphExec exec, CUstream stream);
CUresult cuGraphLaunch_ptsz(CUgraphExec exec, CUstream stream);
CUresult cuStreamBeginCapture_v2_ptsz(CUstream stream, CUstreamCaptureMode mode);
CUresult cuStreamEndCapture_ptsz(CUstream stream, CUgraph *graph);


#endif

/* CUDA 13 headers no longer declare these, but drivers and applications still
 * resolve them, so they stay hooked. Older headers declare them identically. */
CUresult cuCtxCreate_v2(CUcontext *pctx, unsigned int flags, CUdevice dev);
CUresult cuCtxCreate_v3(CUcontext *pctx, CUexecAffinityParam *paramsArray, int numParams,
                        unsigned int flags, CUdevice dev);

#undef cuGetProcAddress
CUresult cuGetProcAddress( const char* symbol, void** pfn, int  cudaVersion, cuuint64_t flags );
#undef cuGraphInstantiate
CUresult cuGraphInstantiate(CUgraphExec *phGraphExec, CUgraph hGraph, CUgraphNode *phErrorNode, char *logBuffer, size_t bufferSize);
CUresult cuGraphInstantiate_v2(CUgraphExec *phGraphExec, CUgraph hGraph, CUgraphNode *phErrorNode, char *logBuffer, size_t bufferSize);
#undef cuGraphExecUpdate
CUresult cuGraphExecUpdate(CUgraphExec hGraphExec, CUgraph hGraph, CUgraphNode *hErrorNode_out,
                           CUgraphExecUpdateResult *updateResult_out);
#undef cuGraphExecKernelNodeSetParams
CUresult cuGraphExecKernelNodeSetParams(CUgraphExec hGraphExec, CUgraphNode hNode,
                                        const CUDA_KERNEL_NODE_PARAMS_v1 *nodeParams);


#undef cuStreamBeginCapture
CUresult cuStreamBeginCapture_v2(CUstream stream, CUstreamCaptureMode mode);
#undef cuStreamBeginCaptureToGraph
CUresult cuStreamBeginCaptureToGraph(CUstream stream, CUgraph graph, const CUgraphNode *deps,
                                     const CUgraphEdgeData *data, size_t count, CUstreamCaptureMode mode);
CUresult cuStreamBeginCaptureToGraph_ptsz(CUstream stream, CUgraph graph, const CUgraphNode *deps,
                                          const CUgraphEdgeData *data, size_t count, CUstreamCaptureMode mode);
#undef cuStreamEndCapture
CUresult cuStreamEndCapture(CUstream stream, CUgraph *graph);

#undef cuStreamBeginCapture
CUresult cuStreamBeginCapture(CUstream stream);
CUresult cuStreamBeginCapture_ptsz(CUstream stream);

#undef cuGraphAddNode
CUresult cuGraphAddNode(CUgraphNode *node, CUgraph graph, const CUgraphNode *deps,
                        size_t count, CUgraphNodeParams *params);
CUresult cuGraphAddNode_v2(CUgraphNode *node, CUgraph graph, const CUgraphNode *deps,
                           const CUgraphEdgeData *data, size_t count, CUgraphNodeParams *params);
CUresult cuGraphAddNode_v3(CUgraphNode *node, CUgraph graph, const CUgraphNode *deps,
                           const CUgraphEdgeData *data, size_t count, CUgraphNodeParams *params);
CUresult cuMemcpyHtoDAsync_v2_ptsz(CUdeviceptr dst, const void *src, size_t size, CUstream stream);
CUresult cuMemcpyDtoHAsync_v2_ptsz(void *dst, CUdeviceptr src, size_t size, CUstream stream);
CUresult cuMemcpyDtoDAsync_v2_ptsz(CUdeviceptr dst, CUdeviceptr src, size_t size, CUstream stream);
CUresult cuMemsetD8Async_ptsz(CUdeviceptr ptr, unsigned char value, size_t count, CUstream stream);
CUresult cuMemsetD2D8Async_ptsz(CUdeviceptr ptr, size_t pitch, unsigned char value, size_t width,
    size_t height, CUstream stream);
CUresult cuMemsetD16Async_ptsz(CUdeviceptr ptr, uint16_t value, size_t count, CUstream stream);
CUresult cuMemsetD2D16Async_ptsz(CUdeviceptr ptr, size_t pitch, uint16_t value, size_t width, size_t height,
    CUstream stream);
CUresult cuMemsetD32Async_ptsz(CUdeviceptr ptr, unsigned int value, size_t count, CUstream stream);
CUresult cuMemsetD2D32Async_ptsz(CUdeviceptr ptr, size_t pitch, unsigned int value, size_t width,
    size_t height, CUstream stream);
CUresult cuLaunchKernel_ptsz(CUfunction function, unsigned int gx, unsigned int gy, unsigned int gz,
                              unsigned int bx, unsigned int by, unsigned int bz, unsigned int shared,
                              CUstream stream, void **params, void **extra);

CUresult cuMemcpy2DAsync_v2_ptsz(const CUDA_MEMCPY2D *copy, CUstream stream);
CUresult cuMemcpy3DAsync_v2_ptsz(const CUDA_MEMCPY3D *copy, CUstream stream);
CUresult cuMemcpy3DPeerAsync_ptsz(const CUDA_MEMCPY3D_PEER *copy, CUstream stream);
CUresult cuMemcpyPeerAsync_ptsz(CUdeviceptr dst, CUcontext dst_ctx, CUdeviceptr src, CUcontext src_ctx,
                                 size_t size, CUstream stream);
CUresult cuMemPrefetchAsync_ptsz(CUdeviceptr ptr, size_t count, CUdevice dev, CUstream stream);
CUresult cuMemPrefetchAsync_v2_ptsz(CUdeviceptr ptr, size_t count, CUmemLocation location, unsigned int flags,
                                    CUstream stream);
CUresult cuLaunchCooperativeKernel_ptsz(CUfunction function, unsigned int gx, unsigned int gy, unsigned int gz,
                                        unsigned int bx, unsigned int by, unsigned int bz,
                                        unsigned int shared, CUstream stream, void **params);
CUresult cuMemcpy_ptds(CUdeviceptr dst, CUdeviceptr src, size_t size);
CUresult cuMemcpyHtoD_v2_ptds(CUdeviceptr dst, const void *src, size_t size);
CUresult cuMemcpyDtoH_v2_ptds(void *dst, CUdeviceptr src, size_t size);
CUresult cuMemcpyDtoD_v2_ptds(CUdeviceptr dst, CUdeviceptr src, size_t size);
CUresult cuMemcpyAtoD_v2_ptds(CUdeviceptr dst, CUarray src, size_t src_offset, size_t size);
CUresult cuMemcpyDtoA_v2_ptds(CUarray dst, size_t dst_offset, CUdeviceptr src, size_t size);
CUresult cuMemcpyPeer_ptds(CUdeviceptr dst, CUcontext dst_ctx, CUdeviceptr src, CUcontext src_ctx, size_t size);
CUresult cuMemcpy2D_v2_ptds(const CUDA_MEMCPY2D *copy);
CUresult cuMemcpy2DUnaligned_v2_ptds(const CUDA_MEMCPY2D *copy);
CUresult cuMemcpy3D_v2_ptds(const CUDA_MEMCPY3D *copy);
CUresult cuMemcpy3DPeer_ptds(const CUDA_MEMCPY3D_PEER *copy);
CUresult cuMemsetD8_v2_ptds(CUdeviceptr ptr, unsigned char value, size_t count);
CUresult cuMemsetD2D8_v2_ptds(CUdeviceptr ptr, size_t pitch, unsigned char value, size_t width, size_t height);
CUresult cuMemsetD16_v2_ptds(CUdeviceptr ptr, uint16_t value, size_t count);
CUresult cuMemsetD2D16_v2_ptds(CUdeviceptr ptr, size_t pitch, uint16_t value, size_t width, size_t height);
CUresult cuMemsetD32_v2_ptds(CUdeviceptr ptr, unsigned int value, size_t count);
CUresult cuMemsetD2D32_v2_ptds(CUdeviceptr ptr, size_t pitch, unsigned int value, size_t width, size_t height);
CUresult cuLaunchKernelEx_ptsz(const CUlaunchConfig *config, CUfunction function, void **params, void **extra);
