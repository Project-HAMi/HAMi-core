/* libvgpu/src/hami_core_export.c */
#include "include/hami_core_export.h"

#include <pthread.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "include/libcuda_hook.h"
#include "include/libvgpu.h"
#include "allocator/allocator.h"
#include "multiprocess/multiprocess_memory_limit.h"

#define HAMI_EXPORT __attribute__((visibility("default")))

static pthread_mutex_t g_core_lock = PTHREAD_MUTEX_INITIALIZER;
/* CORE_PENDING until cuInit has run with a final answer. CORE_NO_DEVICE is
 * final too: the process sees no CUDA device (for example
 * CUDA_VISIBLE_DEVICES=-1), and calling cuInit again cannot change that. */
enum { CORE_PENDING = 0, CORE_READY = 1, CORE_NO_DEVICE = 2 };
static int g_core_ready = CORE_PENDING;

/* The limit queries can run on several threads, and the process may fork()
 * during initialization. A fork while a thread holds g_core_lock leaves the
 * child with a permanently locked mutex, and a child that inherits
 * CORE_READY would skip the re-initialization HAMi-core's own atfork
 * handler (childReinitPostInit) performs. Reset both in the child so it
 * initializes again from scratch. CORE_NO_DEVICE is kept: the child has the
 * same environment, and calling cuInit in a child whose parent got
 * CUDA_ERROR_NO_DEVICE crashes inside the driver. */
static void core_after_fork_child(void) {
    pthread_mutex_init(&g_core_lock, NULL);
    if (__atomic_load_n(&g_core_ready, __ATOMIC_ACQUIRE) == CORE_READY) {
        __atomic_store_n(&g_core_ready, CORE_PENDING, __ATOMIC_RELEASE);
    }
}
static void register_atfork(void) {
    pthread_atfork(NULL, NULL, core_after_fork_child);
}

/* No CUDA driver: initialize through NVML, retried while nvmlInit fails. */
static int core_init_nocuda(void) {
    if (nvmlInit_v2() != NVML_SUCCESS) return CORE_PENDING;
    ensure_post_init();
    return CORE_READY;
}

static int core_state_result(int state) {
    if (state == CORE_READY) return 0;
    if (state == CORE_NO_DEVICE) return -2;
    return -1;
}

HAMI_EXPORT int hami_core_init(void) {
    int state = __atomic_load_n(&g_core_ready, __ATOMIC_ACQUIRE);
    if (state != CORE_PENDING) return core_state_result(state);
    static pthread_once_t atfork_once = PTHREAD_ONCE_INIT;
    pthread_once(&atfork_once, register_atfork);
    /* Retry until cuInit succeeds: a failed cuInit returns before postInit
     * builds the NVML-to-CUDA map, so marking it done after a failure would
     * leave that map empty for the rest of the process. The exception is
     * CUDA_ERROR_NO_DEVICE, which is final, so it is recorded and not
     * retried on every call. cuInit can be
     * canceled mid-call (driver admission wait); unlock through a cleanup
     * handler so a cancellation does not leave g_core_lock held forever. */
    pthread_mutex_lock(&g_core_lock);
    pthread_cleanup_push((void (*)(void *))pthread_mutex_unlock, &g_core_lock);
    if (g_core_ready == CORE_PENDING && !cuda_driver_loaded()) {
        __atomic_store_n(&g_core_ready, core_init_nocuda(), __ATOMIC_RELEASE);
    } else if (g_core_ready == CORE_PENDING) {
        CUresult res = cuInit(0);
        if (res == CUDA_SUCCESS) {
            __atomic_store_n(&g_core_ready, CORE_READY, __ATOMIC_RELEASE);
        } else if (res == CUDA_ERROR_NO_DEVICE) {
            __atomic_store_n(&g_core_ready, CORE_NO_DEVICE, __ATOMIC_RELEASE);
        }
    }
    pthread_cleanup_pop(1);  /* unlocks g_core_lock */
    return core_state_result(__atomic_load_n(&g_core_ready, __ATOMIC_ACQUIRE));
}

HAMI_EXPORT int hami_core_reserve_memory(int dev, size_t size) {
    hami_core_init();
    return reserve_device_memory((CUdevice)dev, size);
}

HAMI_EXPORT void hami_core_release_memory(int dev, size_t size) {
    release_device_memory((CUdevice)dev, size);
}

HAMI_EXPORT void hami_core_get_memory_usage(int dev, uint64_t *pod_total,
                                           uint64_t *self_total) {
    hami_core_init();
    /* Same device index the cuMemGetInfo hook uses for the pod total. Both
     * values come from one pass over the process slots; a process that has
     * charged nothing yet has no slot, and its usage is 0. */
    uint64_t self = 0;
    *pod_total = get_current_device_memory_usage_with_self(cuda_to_nvml_map((unsigned int)dev), &self);
    *self_total = self;
}

HAMI_EXPORT void hami_core_set_reclaim_hook(void (*hook)(void)) {
    allocator_set_reclaim_hook(hook);
}

HAMI_EXPORT void hami_core_memory_op_enter(void) {
    memory_op_enter();
}

HAMI_EXPORT void hami_core_memory_op_leave(void) {
    memory_op_leave();
}

HAMI_EXPORT uint64_t hami_core_get_memory_limit(int dev) {
    hami_core_init();
    return get_current_device_memory_limit(dev);
}

/* Formats a CUDA device UUID the way NVML prints one. */
static void format_cuda_uuid(const CUuuid *u, char out[48]) {
    const unsigned char *b = (const unsigned char *)u->bytes;
    snprintf(out, 48,
             "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-"
             "%02x%02x%02x%02x%02x%02x",
             b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
             b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
}

/* CUDA ordinal without the driver: CUDA_VISIBLE_DEVICES order (stopping at
 * the first invalid entry, as CUDA does), or NVML order when unset. An empty
 * value hides every device, as it does for CUDA. UUID and MIG entries are not
 * resolved without the driver: the device stays untracked (-1), as it was
 * before this path existed, instead of having its allocations refused.
 * HAMi-core keeps slots for CUDA_DEVICE_MAX_COUNT devices: a GPU past them
 * stays untracked, and the entries after it still count. */
static int nocuda_nvml_to_cuda(unsigned int nvml_index) {
    unsigned int nvml_count = 0;
    if (nvmlDeviceGetCount_v2(&nvml_count) != NVML_SUCCESS) return -2;
    if (nvml_index >= nvml_count || nvml_index >= CUDA_DEVICE_MAX_COUNT) return -1;
    const char *p = getenv("CUDA_VISIBLE_DEVICES");
    if (p == NULL) return (int)nvml_index;
    for (int cuda = 0; *p != '\0' && cuda < CUDA_DEVICE_MAX_COUNT; cuda++) {
        if (strncmp(p, "GPU-", 4) == 0 || strncmp(p, "MIG-", 4) == 0) return -1;
        char *end;
        long v = strtol(p, &end, 10);
        if (end == p || (*end != ',' && *end != '\0') ||
            v < 0 || (unsigned long)v >= nvml_count) {
            break;
        }
        if ((unsigned int)v == nvml_index) return cuda;
        p = *end == ',' ? end + 1 : end;
    }
    return -1;
}

HAMI_EXPORT int hami_core_nvml_to_cuda(unsigned int nvml_index) {
    /* The limit slots are valid only after a successful cuInit. With no
     * CUDA device at all, no device can match: report a miss, not a
     * transient failure, so the caller does not retry forever. */
    int init = hami_core_init();
    if (init == -2) return -1;
    if (init != 0) return -2;
    if (!cuda_driver_loaded()) return nocuda_nvml_to_cuda(nvml_index);

    /* Match the device by UUID, not by enumeration index. NVML and CUDA may
     * enumerate GPUs in different orders, and CUDA_VISIBLE_DEVICES may hold
     * UUIDs or end at an invalid entry, so an index map parsed from it can
     * pick the wrong ordinal. This also never reads the shared
     * cuda_to_nvml_map_array, which nvml_preInit() resets without a lock.
     * A failed driver query returns -2 (not known yet); -1 is returned only
     * for a device confirmed not visible to CUDA. */
    unsigned int nvml_count = 0;
    if (nvmlDeviceGetCount_v2(&nvml_count) != NVML_SUCCESS) return -2;
    if (nvml_index >= nvml_count) return -1;

    nvmlDevice_t nvml_dev;
    char nvml_uuid[NVML_DEVICE_UUID_V2_BUFFER_SIZE];
    if (nvmlDeviceGetHandleByIndex_v2(nvml_index, &nvml_dev) != NVML_SUCCESS ||
        nvmlDeviceGetUUID(nvml_dev, nvml_uuid, sizeof(nvml_uuid)) != NVML_SUCCESS) {
        return -2;
    }

    int visible = 0;
    if (cuDeviceGetCount(&visible) != CUDA_SUCCESS) return -2;
    for (int i = 0; i < visible; i++) {
        CUdevice dev;
        CUuuid uuid;
        char cuda_uuid[48];
        if (cuDeviceGet(&dev, i) != CUDA_SUCCESS ||
            cuDeviceGetUuid(&uuid, dev) != CUDA_SUCCESS) {
            return -2;
        }
        format_cuda_uuid(&uuid, cuda_uuid);
        if (strcmp(cuda_uuid, nvml_uuid) == 0) return i;
    }
    return -1;
}

HAMI_EXPORT int hami_core_cuda_index_for_uuid(const uint8_t uuid[16]) {
    /* cuInit first: it loads the NVML override that ensure_device_uuid_table()
     * needs and installs the reordered CUDA->NVML map. */
    int init = hami_core_init();
    if (init == -2) return -1;   /* no CUDA device: a clean miss, not transient */
    if (init != 0) return -2;
    int nvml = nvml_index_for_device_uuid(uuid);
    if (nvml < 0) return nvml;   /* -1 no match, -2 not ready */
    return hami_core_nvml_to_cuda((unsigned int)nvml);
}

HAMI_EXPORT int hami_core_device_count(void) {
    int init = hami_core_init();
    if (init == -2) return -1;   /* no CUDA device: a clean miss for the zero-UUID path */
    if (init != 0) return -2;
    return shared_region_device_count();
}
