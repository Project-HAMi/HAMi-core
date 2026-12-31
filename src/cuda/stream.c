#include "include/libcuda_hook.h"
#include "allocator/allocator.h"

CUresult cuStreamCreate(CUstream *phstream, unsigned int flags){
    LOG_INFO("cuStreamCreate %p",phstream);
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry,cuStreamCreate,phstream,flags);
    return res;
}

/* Refund freed pool memory the driver has released by now. */
static void refresh_pools(void) {
    memory_op_enter();
    async_pool_limit_synced();
    memory_op_leave();
}

/** Destroy a stream and retire its fallback graph-accounting identity on success. */
CUresult cuStreamDestroy_v2 ( CUstream hStream ){
    LOG_DEBUG("cuStreamDestroy_v2 %p",hStream);
    CUresult res = graph_stream_destroy(hStream);
    /* The destroy does not wait for the stream's work, so neither does this:
     * what the driver has not released yet stays charged until a later sync. */
    if (res == CUDA_SUCCESS) refresh_pools();
    return res;
}

/** Wait for an event, then refund freed pool memory the driver released. */
CUresult cuEventSynchronize(CUevent hEvent) {
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuEventSynchronize, hEvent);
    if (res == CUDA_SUCCESS) refresh_pools();
    return res;
}

/** Synchronize a stream and release graph charges covered by the submission snapshot. */
CUresult cuStreamSynchronize(CUstream hstream) {
    LOG_DEBUG("cuStreamSync %p", hstream);
    uint64_t submitted = graph_sync_begin();
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuStreamSynchronize, hstream);
    if (res == CUDA_SUCCESS) {
        memory_op_enter();
        graph_synchronized(NULL, hstream, 0, submitted);
        async_pool_limit_synced();
        memory_op_leave();
    }
    return res;
}

/** Synchronize with per-thread semantics for a NULL stream. */
CUresult cuStreamSynchronize_ptsz(CUstream stream) {
    return cuStreamSynchronize(stream == NULL ? CU_STREAM_PER_THREAD : stream);
}
