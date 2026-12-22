#include "vulkan/physdev_index.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#include "vulkan/dispatch.h"
#include "include/hami_core_export.h"

static int hami_vk_trace_enabled_local(void) {
    /* Hooks run on many threads; read and fill the cache atomically so the
     * first concurrent calls are not a data race. getenv() is idempotent. */
    static int cached = -1;
    int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (v < 0) {
        const char *e = getenv("HAMI_VK_TRACE");
        v = (e && e[0] == '1') ? 1 : 0;
        __atomic_store_n(&cached, v, __ATOMIC_RELAXED);
    }
    return v;
}
#define HAMI_TRACE(fmt, ...) do {                                              \
    if (hami_vk_trace_enabled_local()) {                                        \
        fprintf(stderr, "HAMI_VK_TRACE: " fmt "\n", ##__VA_ARGS__);             \
        fflush(stderr);                                                         \
    }                                                                           \
} while (0)

#define HAMI_VK_UUID_CACHE_SIZE 32

/* Keyed by the physical device's UUID, not its VkPhysicalDevice handle: the
 * loader can reuse a handle value for a different GPU in a later instance,
 * so a handle-keyed entry could return a stale ordinal. The UUID is stable
 * per physical GPU across instances. */
typedef struct {
    uint8_t uuid[16];
    int index;
} uuid_cache_entry_t;

static uuid_cache_entry_t g_cache[HAMI_VK_UUID_CACHE_SIZE];
static int g_cache_fill = 0;
static pthread_mutex_t g_cache_lock = PTHREAD_MUTEX_INITIALIZER;

/* A fork() while a thread holds g_cache_lock leaves the child with a
 * permanently locked mutex. Reset it in the child, matching the atfork
 * handling in hami_core_export.c for g_core_lock. */
static void physdev_after_fork_child(void) {
    pthread_mutex_init(&g_cache_lock, NULL);
}
static void physdev_register_atfork(void) {
    pthread_atfork(NULL, NULL, physdev_after_fork_child);
}

static int is_zero_uuid(const uint8_t u[16]) {
    for (int i = 0; i < 16; i++) {
        if (u[i] != 0) return 0;
    }
    return 1;
}

#define HAMI_VK_VENDOR_NVIDIA 0x10DEu

static int resolve_via_vulkan_props(VkPhysicalDevice p, uint8_t out_uuid[16], uint32_t *vendor) {
    /* Read the deviceUUID through the owning instance's next-layer
     * GetPhysicalDeviceProperties2. The dispatch is copied under the
     * registry lock, so destroying another instance meanwhile is safe. */
    hami_instance_dispatch_t inst;
    if (hami_instance_snapshot_for(p, &inst) != 0 || !inst.next_gipa) {
        HAMI_TRACE("resolve_via_vulkan_props: owning instance not registered");
        return -1;
    }
    /* Read the vendor with the Vulkan 1.0 query first. Another vendor's GPU
     * or a software renderer needs no UUID, and some of them crash when
     * Properties2 is called on an instance that did not enable it. */
    PFN_vkGetPhysicalDeviceProperties get1 =
        (PFN_vkGetPhysicalDeviceProperties)
            inst.next_gipa(inst.handle, "vkGetPhysicalDeviceProperties");
    if (!get1) {
        HAMI_TRACE("resolve_via_vulkan_props: no vkGetPhysicalDeviceProperties");
        return -1;
    }
    VkPhysicalDeviceProperties base;
    get1(p, &base);
    *vendor = base.vendorID;
    if (base.vendorID != HAMI_VK_VENDOR_NVIDIA) return 0;

    PFN_vkGetPhysicalDeviceProperties2 get2 =
        (PFN_vkGetPhysicalDeviceProperties2)
            inst.next_gipa(inst.handle, "vkGetPhysicalDeviceProperties2");
    if (!get2) {
        get2 = (PFN_vkGetPhysicalDeviceProperties2)
            inst.next_gipa(inst.handle, "vkGetPhysicalDeviceProperties2KHR");
    }
    if (!get2) {
        HAMI_TRACE("resolve_via_vulkan_props: no vkGetPhysicalDeviceProperties2");
        return -1;
    }
    VkPhysicalDeviceIDProperties id = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES,
        .pNext = NULL,
    };
    VkPhysicalDeviceProperties2 props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &id,
    };
    get2(p, &props);
    memcpy(out_uuid, id.deviceUUID, 16);
    *vendor = props.properties.vendorID;
    return 0;
}

/* Looks a UUID up in the cache. Caller holds g_cache_lock. */
static int cache_find(const uint8_t uuid[16], int *idx) {
    for (int i = 0; i < g_cache_fill; i++) {
        if (memcmp(g_cache[i].uuid, uuid, 16) == 0) {
            *idx = g_cache[i].index;
            return 1;
        }
    }
    return 0;
}

/* Resolves an NVIDIA physical device's UUID to its CUDA ordinal through
 * HAMi-core, which owns the single NVML view of the devices. */
static int resolve_nvidia(const uint8_t vk_uuid[16]) {
    int cuda;
    if (is_zero_uuid(vk_uuid)) {
        /* Some NVIDIA driver+container configurations report a zero
         * deviceUUID. With exactly one GPU visible — the standard HAMi model
         * of one device per container — map to it; otherwise there is no
         * reliable mapping and the device stays transient so allocations do
         * not bypass the limit. */
        int n = hami_core_device_count();
        if (n == -1) return HAMI_VK_NO_MATCH;   /* no CUDA device: a clean miss */
        if (n != 1) return HAMI_VK_TRANSIENT;   /* not ready, or several GPUs */
        cuda = hami_core_nvml_to_cuda(0);
    } else {
        cuda = hami_core_cuda_index_for_uuid(vk_uuid);
    }
    HAMI_TRACE("physdev_index resolve -> cuda=%d", cuda);
    if (cuda >= 0) return cuda;
    /* -1: a GPU HAMi-core keeps no limit for (hidden from CUDA / no match);
     * -2: not initialized or a driver query failed, retry later. */
    return cuda == -1 ? HAMI_VK_NO_MATCH : HAMI_VK_TRANSIENT;
}

int hami_vk_physdev_index(VkPhysicalDevice p) {
    static pthread_once_t atfork_once = PTHREAD_ONCE_INIT;
    pthread_once(&atfork_once, physdev_register_atfork);
    uint8_t vk_uuid[16];
    uint32_t vendor = 0;
    if (resolve_via_vulkan_props(p, vk_uuid, &vendor) != 0) return HAMI_VK_TRANSIENT;
    /* A software renderer or another vendor's GPU is never one HAMi tracks.
     * Decide that before NVML, which may fail on such a node and would
     * otherwise make the device look transient. Cheap to recompute, so it
     * is not cached. */
    if (vendor != HAMI_VK_VENDOR_NVIDIA) {
        HAMI_TRACE("physdev_index vendor=0x%x is not NVIDIA -> no match", vendor);
        return HAMI_VK_NO_MATCH;
    }

    int idx;
    pthread_mutex_lock(&g_cache_lock);
    int hit = cache_find(vk_uuid, &idx);
    pthread_mutex_unlock(&g_cache_lock);
    if (hit) return idx;

    idx = resolve_nvidia(vk_uuid);
    HAMI_TRACE("physdev_index physDev=%p -> %d", (void *)p, idx);
    if (idx == HAMI_VK_TRANSIENT) return HAMI_VK_TRANSIENT;

    pthread_mutex_lock(&g_cache_lock);
    int cached;
    if (cache_find(vk_uuid, &cached)) {
        /* Another thread resolved it first; keep one entry. */
        idx = cached;
    } else if (g_cache_fill < HAMI_VK_UUID_CACHE_SIZE) {
        memcpy(g_cache[g_cache_fill].uuid, vk_uuid, 16);
        g_cache[g_cache_fill].index = idx;
        g_cache_fill++;
    }
    pthread_mutex_unlock(&g_cache_lock);
    return idx;
}
