#include "include/libcuda_hook.h"
#include "include/libvgpu.h"
#include "include/utils.h"
#include "multiprocess/multiprocess_memory_limit.h"

#include "allocator/allocator.h"
#include "include/memory_limit.h"

CUresult CUDAAPI cuDeviceGetAttribute ( int* pi, CUdevice_attribute attrib, CUdevice dev ) {
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuDeviceGetAttribute,pi,attrib,dev);
    return res;
}

CUresult cuDeviceGet(CUdevice *device,int ordinal){
    LOG_DEBUG("into cuDeviceGet ordinal=%d\n",ordinal);
    /* No libcuda: no entry to call. */
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuDeviceGet) == NULL)
        return CUDA_ERROR_NOT_INITIALIZED;
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuDeviceGet,device,ordinal);
    return res;
}

CUresult cuDeviceGetCount( int* count ) {
    LOG_DEBUG("into cuDeviceGetCount");
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuDeviceGetCount,count);
    if (res == CUDA_SUCCESS && count != NULL) {
        LOG_DEBUG("cuDeviceGetCount res=%d count=%d", res, *count);
    } else {
        LOG_DEBUG("cuDeviceGetCount res=%d", res);
    }
    return res;
}

CUresult cuDeviceGetName(char *name, int len, CUdevice dev) {
    LOG_DEBUG("into cuDeviceGetName");
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuDeviceGetName, name, len, dev);
    return res;
}

CUresult cuDeviceCanAccessPeer( int* canAccessPeer, CUdevice dev, CUdevice peerDev ) {
    LOG_INFO("into cuDeviceCanAccessPeer %d %d",dev,peerDev);
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuDeviceCanAccessPeer,canAccessPeer,dev,peerDev);
}

CUresult cuDeviceGetP2PAttribute(int *value, CUdevice_P2PAttribute attrib,
                                 CUdevice srcDevice, CUdevice dstDevice) {
    LOG_DEBUG("into cuDeviceGetP2PAttribute\n");
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuDeviceGetP2PAttribute, value,
                         attrib, srcDevice, dstDevice);
}

CUresult cuDeviceGetByPCIBusId(CUdevice *dev, const char *pciBusId) {
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuDeviceGetByPCIBusId, dev,
                         pciBusId);
}

CUresult cuDeviceGetPCIBusId(char *pciBusId, int len, CUdevice dev) {
    LOG_INFO("into cuDeviceGetPCIBusId dev=%d len=%d",dev,len);
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuDeviceGetPCIBusId, pciBusId, len,
                        dev);
    return res;
}

#if CUDA_VERSION < 13000
CUresult cuDeviceGetUuid(CUuuid* uuid,CUdevice dev) {
    LOG_DEBUG("into cuDeviceGetUuid dev=%d",dev);
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuDeviceGetUuid,uuid,dev);
    return res;
}
#endif

CUresult cuDeviceGetUuid_v2(CUuuid* uuid, CUdevice dev) {
    LOG_DEBUG("into cuDeviceGetUuid_v2 dev=%d", dev);
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuDeviceGetUuid_v2, uuid, dev);
    return res;
}

CUresult cuDeviceGetDefaultMemPool(CUmemoryPool *pool_out, CUdevice dev) {
    LOG_DEBUG("cuDeviceGetDefaultMemPool");
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuDeviceGetDefaultMemPool,
                         pool_out, dev);
}

CUresult cuDeviceGetMemPool(CUmemoryPool *pool, CUdevice dev){
    LOG_DEBUG("cuDeviceGetMemPool");
    return CUDA_OVERRIDE_CALL(cuda_library_entry, cuDeviceGetMemPool, pool, dev);
}

CUresult cuDeviceGetLuid(char *luid, unsigned int *deviceNodeMask,
                         CUdevice dev) {
  LOG_DEBUG("cuDeviceGetLuid");
  return CUDA_OVERRIDE_CALL(cuda_library_entry, cuDeviceGetLuid, luid,
                         deviceNodeMask, dev);
}

CUresult cuDeviceTotalMem_v2 ( size_t* bytes, CUdevice dev ) {
    LOG_DEBUG("into cuDeviceTotalMem");
    ENSURE_INITIALIZED();
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuDeviceTotalMem_v2, bytes, dev);
    if (res != CUDA_SUCCESS || bytes == NULL) {
        return res;
    }
    /* A limit of 0 means unlimited, and a limit above the device cannot be
     * handed out: report the smaller of limit and the real total. */
    size_t limit = get_current_device_memory_limit(dev);
    if (limit != 0 && limit < *bytes) {
        *bytes = limit;
    }
    return CUDA_SUCCESS;
}

CUresult cuDriverGetVersion(int *driverVersion) {
    /* The runtime may query the version before cuInit. On WSL this can
     * be the first call that loads and resolves the actual driver. */
    if (!cuda_driver_loaded() || !CUDA_FIND_ENTRY(cuda_library_entry, cuDriverGetVersion))
        return CUDA_ERROR_NOT_INITIALIZED;
    driver_init_enter();
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuDriverGetVersion, driverVersion);
    driver_init_leave();
    if ((res==CUDA_SUCCESS) && (driverVersion!=NULL)) {
        LOG_INFO("driver version=%d",*driverVersion);
    }
    return res;
}

/* CUPTI calls this before cuInit, so on WSL it can be the first call too. */
CUresult cuGetExportTable(const void **ppExportTable, const CUuuid *pExportTableId) {
    if (!cuda_driver_loaded() || !CUDA_FIND_ENTRY(cuda_library_entry, cuGetExportTable))
        return CUDA_ERROR_NOT_INITIALIZED;
    driver_init_enter();
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuGetExportTable, ppExportTable, pExportTableId);
    driver_init_leave();
    return res;
}

CUresult cuDeviceGetTexture1DLinearMaxWidth(size_t *maxWidthInElements, CUarray_format format, unsigned numChannels, CUdevice dev){
    LOG_DEBUG("cuDeviceGetTexture1DLinearMaxWidth");
    return CUDA_OVERRIDE_CALL(cuda_library_entry,cuDeviceGetTexture1DLinearMaxWidth,maxWidthInElements,format,numChannels,dev);
}

CUresult cuDeviceSetMemPool(CUdevice dev, CUmemoryPool pool) {
    LOG_DEBUG("cuDeviceSetMemPool");
    return set_device_mem_pool_raw(dev, pool);
}

CUresult cuFlushGPUDirectRDMAWrites(CUflushGPUDirectRDMAWritesTarget target, CUflushGPUDirectRDMAWritesScope scope) {
   LOG_DEBUG("cuFlushGPUDirectRDMAWrites");
   return CUDA_OVERRIDE_CALL(cuda_library_entry,cuFlushGPUDirectRDMAWrites,target,scope);
}
