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

static pthread_once_t g_core_init = PTHREAD_ONCE_INIT;
static void core_init_once(void) { (void)cuInit(0); }

HAMI_EXPORT void hami_core_init(void) {
    pthread_once(&g_core_init, core_init_once);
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
    hami_core_init();
    unsigned int cuda = nvml_to_cuda_map(nvml_index);
    if (cuda >= CUDA_DEVICE_MAX_COUNT) return -1;
    return (int)cuda;
}
