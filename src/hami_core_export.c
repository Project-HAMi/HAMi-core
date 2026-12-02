/* libvgpu/src/hami_core_export.c */
#include "include/hami_core_export.h"

#include <pthread.h>
#include <stdint.h>
#include <stddef.h>
#include <time.h>

#include "include/libcuda_hook.h"
#include "include/libvgpu.h"
#include "allocator/allocator.h"
#include "multiprocess/multiprocess_memory_limit.h"

#define HAMI_EXPORT __attribute__((visibility("default")))

static pthread_mutex_t g_core_lock = PTHREAD_MUTEX_INITIALIZER;
static int g_core_ready = 0;

HAMI_EXPORT int hami_core_init(void) {
    if (__atomic_load_n(&g_core_ready, __ATOMIC_ACQUIRE)) return 0;
    /* Retry until cuInit succeeds: a failed cuInit returns before
     * postInit builds the NVML-to-CUDA map, so marking it done after a
     * failure would leave that map empty for the rest of the process. */
    pthread_mutex_lock(&g_core_lock);
    if (!g_core_ready && cuInit(0) == CUDA_SUCCESS) {
        __atomic_store_n(&g_core_ready, 1, __ATOMIC_RELEASE);
    }
    int ready = g_core_ready;
    pthread_mutex_unlock(&g_core_lock);
    return ready ? 0 : -1;
}

HAMI_EXPORT int hami_core_reserve_memory(int dev, size_t size) {
    hami_core_init();
    return reserve_device_memory((CUdevice)dev, size);
}

HAMI_EXPORT void hami_core_release_memory(int dev, size_t size) {
    release_device_memory((CUdevice)dev, size);
}

HAMI_EXPORT uint64_t hami_core_get_memory_limit(int dev) {
    hami_core_init();
    return get_current_device_memory_limit(dev);
}

HAMI_EXPORT int hami_core_nvml_to_cuda(unsigned int nvml_index) {
    /* The map is valid only after a successful cuInit. */
    if (hami_core_init() != 0) return -2;
    /* nvml_to_cuda_map reports an NVML error and an unmapped device the
     * same way; check NVML first so only a real miss returns -1. */
    unsigned int count = 0;
    if (nvmlDeviceGetCount_v2(&count) != NVML_SUCCESS) return -2;
    unsigned int cuda = nvml_to_cuda_map(nvml_index);
    if (cuda >= CUDA_DEVICE_MAX_COUNT) return -1;
    return (int)cuda;
}
