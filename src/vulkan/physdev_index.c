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

/* Minimal NVML shim — only the symbols we need, resolved from the NVML
 * library already linked into libvgpu.so. Keeping this file independent of
 * the full NVML header avoids coupling with HAMi-core's NVML-override shim. */
typedef void *nvmlDevice_t;
typedef int   nvmlReturn_t;
#define NVML_SUCCESS 0
extern nvmlReturn_t nvmlInit_v2(void);
extern nvmlReturn_t nvmlDeviceGetCount_v2(unsigned int *count);
extern nvmlReturn_t nvmlDeviceGetHandleByIndex_v2(unsigned int idx, nvmlDevice_t *dev);
extern nvmlReturn_t nvmlDeviceGetUUID(nvmlDevice_t dev, char *uuid, unsigned int length);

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

static pthread_mutex_t g_nvml_lock = PTHREAD_MUTEX_INITIALIZER;
static int g_nvml_initialized = 0;

/* A fork() while a thread holds g_cache_lock or g_nvml_lock leaves the child
 * with a permanently locked mutex. The child also inherits g_nvml_initialized,
 * but NVML's own state does not survive the fork, so the child must initialize
 * again. Reset both mutexes and the init flag in the child, matching the
 * atfork handling in hami_core_export.c for g_core_lock. */
static void physdev_after_fork_child(void) {
    pthread_mutex_init(&g_cache_lock, NULL);
    pthread_mutex_init(&g_nvml_lock, NULL);
    __atomic_store_n(&g_nvml_initialized, 0, __ATOMIC_RELEASE);
}
static void physdev_register_atfork(void) {
    pthread_atfork(NULL, NULL, physdev_after_fork_child);
}

/* Initializes NVML at most once across threads. resolve() runs without the
 * cache lock, so the init state needs its own serialization; otherwise two
 * cache misses could each call nvmlInit_v2 and race on g_nvml_initialized.
 * Returns 0 on success, -1 when NVML is not ready yet. */
static int ensure_nvml(void) {
    if (__atomic_load_n(&g_nvml_initialized, __ATOMIC_ACQUIRE)) return 0;
    int rv = 0;
    pthread_mutex_lock(&g_nvml_lock);
    if (!g_nvml_initialized) {
        nvmlReturn_t r = nvmlInit_v2();
        HAMI_TRACE("nvmlInit_v2 -> %d", (int)r);
        if (r != NVML_SUCCESS) rv = -1;
        else __atomic_store_n(&g_nvml_initialized, 1, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&g_nvml_lock);
    return rv;
}

static int parse_nvml_uuid(const char *s, uint8_t out[16]) {
    /* NVML typically formats as "GPU-590c05ea-a735-d6ce-75cb-c6b06baecf21"
     * (32 hex chars + 4 hyphens after "GPU-" prefix). Skip the prefix and
     * any hyphens, read 16 bytes as hex pairs. */
    if (strncmp(s, "GPU-", 4) == 0) s += 4;
    for (int i = 0; i < 16; i++) {
        while (*s == '-') s++;
        if (!s[0] || !s[1]) return -1;
        unsigned int v;
        if (sscanf(s, "%2x", &v) != 1) return -1;
        out[i] = (uint8_t)v;
        s += 2;
    }
    return 0;
}

static void hami_log_uuid(const char *tag, const uint8_t u[16]) {
    if (!hami_vk_trace_enabled_local()) return;
    fprintf(stderr, "HAMI_VK_TRACE: %s = "
                    "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x\n",
            tag, u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7],
            u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]);
    fflush(stderr);
}

static int is_zero_uuid(const uint8_t u[16]) {
    for (int i = 0; i < 16; i++) {
        if (u[i] != 0) return 0;
    }
    return 1;
}

static int nvml_index_for_uuid(const uint8_t vk_uuid[16]) {
    if (ensure_nvml() != 0) return HAMI_VK_TRANSIENT;
    unsigned int count = 0;
    nvmlReturn_t rc = nvmlDeviceGetCount_v2(&count);
    HAMI_TRACE("nvmlDeviceGetCount_v2 -> rc=%d count=%u", (int)rc, count);
    if (rc != NVML_SUCCESS) return HAMI_VK_TRANSIENT;
    hami_log_uuid("vk_uuid (target)", vk_uuid);

    /* Fallback: if Vulkan returned a zero deviceUUID (observed on certain
     * NVIDIA driver+container configurations where the VK_KHR_external_memory
     * ID extension does not populate the UUID into pNext'd struct) AND only
     * one NVML device is visible to this container — which is the standard
     * HAMi operating model where the device-plugin assigns one GPU per
     * container — we can safely map to NVML index 0. Multi-GPU containers
     * fall through to strict UUID matching to avoid mis-binding. */
    if (is_zero_uuid(vk_uuid) && count == 1) {
        HAMI_TRACE("nvml_index_for_uuid: vk_uuid all-zero + NVML count==1 "
                   "-> single-GPU fallback idx=0");
        return 0;
    }
    if (is_zero_uuid(vk_uuid)) {
        /* No reliable mapping with several GPUs. Reporting "no match"
         * would be cached and let allocations bypass the limit. */
        HAMI_TRACE("nvml_index_for_uuid: vk_uuid all-zero + NVML count=%u -> transient", count);
        return HAMI_VK_TRANSIENT;
    }

    int transient = 0;
    for (unsigned int i = 0; i < count; i++) {
        nvmlDevice_t dev = NULL;
        nvmlReturn_t rh = nvmlDeviceGetHandleByIndex_v2(i, &dev);
        if (rh != NVML_SUCCESS) {
            HAMI_TRACE("nvmlDeviceGetHandleByIndex_v2[%u] -> rc=%d (skip)", i, (int)rh);
            transient = 1;
            continue;
        }
        char uuid_str[96] = {0};
        nvmlReturn_t ru = nvmlDeviceGetUUID(dev, uuid_str, sizeof(uuid_str));
        if (ru != NVML_SUCCESS) {
            HAMI_TRACE("nvmlDeviceGetUUID[%u] -> rc=%d (skip)", i, (int)ru);
            transient = 1;
            continue;
        }
        HAMI_TRACE("nvml[%u] uuid_str='%s'", i, uuid_str);
        uint8_t uuid_bin[16];
        if (parse_nvml_uuid(uuid_str, uuid_bin) != 0) {
            /* An unparseable UUID is a transient read, not a clean miss:
             * caching a no-match here would let this device bypass the
             * limit for the rest of the process. */
            HAMI_TRACE("nvml[%u] parse_nvml_uuid FAILED (transient)", i);
            transient = 1;
            continue;
        }
        hami_log_uuid("nvml uuid_bin", uuid_bin);
        if (memcmp(uuid_bin, vk_uuid, 16) == 0) {
            HAMI_TRACE("nvml[%u] UUID MATCH -> return idx=%d", i, (int)i);
            return (int)i;
        }
    }
    HAMI_TRACE("nvml_index_for_uuid: NO MATCH (transient=%d)", transient);
    return transient ? HAMI_VK_TRANSIENT : HAMI_VK_NO_MATCH;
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

/* Resolves an NVIDIA physical device's UUID to its CUDA ordinal. */
static int resolve_nvidia(const uint8_t vk_uuid[16]) {
    int nvml = nvml_index_for_uuid(vk_uuid);
    if (nvml < 0) return nvml;
    /* HAMi-core's limits and usage are indexed by CUDA ordinal. The two
     * orders differ when CUDA_VISIBLE_DEVICES reorders or hides GPUs. */
    int cuda = hami_core_nvml_to_cuda((unsigned int)nvml);
    HAMI_TRACE("physdev_index nvml=%d -> cuda=%d", nvml, cuda);
    if (cuda >= 0) return cuda;
    /* -1: a GPU hidden from CUDA in this process, which HAMi-core keeps no
     * limit for; -2: not initialized or NVML failed, retry later. */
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
