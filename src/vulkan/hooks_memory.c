#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vulkan/vulkan.h>

#include "vulkan/dispatch.h"
#include "vulkan/budget.h"
#include "vulkan/physdev_index.h"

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

static void clamp_heaps(VkPhysicalDevice p, uint32_t *count, VkMemoryHeap *heaps) {
    HAMI_TRACE("clamp_heaps ENTER physDev=%p count=%u", (void *)p, (unsigned)*count);
    int dev = hami_vk_physdev_index(p);
    HAMI_TRACE("clamp_heaps physdev_index -> dev=%d", dev);
    /* No match (-1) is a device HAMi does not track. Not known yet (-2)
     * leaves this one query unclamped: this hook only reports sizes, it
     * does not charge or enforce anything. */
    if (dev < 0) {
        HAMI_TRACE("clamp_heaps EARLY RETURN (dev<0, unresolved physical device)");
        return;
    }
    size_t budget = hami_budget_of(dev);
    HAMI_TRACE("clamp_heaps dev=%d budget=%zu count=%u", dev, budget, (unsigned)*count);
    if (budget == 0) {
        HAMI_TRACE("clamp_heaps EARLY RETURN (budget=0, unlimited)");
        return;
    }
    for (uint32_t i = 0; i < *count; ++i) {
        if ((heaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0) continue;
        if (heaps[i].size > budget) {
            HAMI_TRACE("clamp_heaps[%u] %" PRIu64 " -> %zu", (unsigned)i,
                       (uint64_t)heaps[i].size, budget);
            heaps[i].size = budget;
        }
    }
}

VKAPI_ATTR void VKAPI_CALL
hami_vkGetPhysicalDeviceMemoryProperties(VkPhysicalDevice p,
                                         VkPhysicalDeviceMemoryProperties *out) {
    HAMI_TRACE("hami_vkGetPhysicalDeviceMemoryProperties physDev=%p", (void *)p);
    hami_instance_dispatch_t d;
    if (hami_instance_snapshot_for(p, &d) != 0 || !d.GetPhysicalDeviceMemoryProperties) {
        HAMI_TRACE("hami_vkGetPhysicalDeviceMemoryProperties: owning instance not registered"
                   " -> out unmodified");
        return;
    }
    d.GetPhysicalDeviceMemoryProperties(p, out);
    clamp_heaps(p, &out->memoryHeapCount, out->memoryHeaps);
}

/* Reports the memory budget of a limited device as what this process can
 * still use under the pod limit: the limit minus what the pod's other
 * processes already use, and never more than the ICD's own budget.
 * heapUsage is this process's real usage and is left unchanged. Every
 * heapBudget also stays within the heap size reported for it, as
 * VK_EXT_memory_budget requires. */
static void clamp_budget_pnext(VkPhysicalDevice p,
                               const VkMemoryHeap *heaps,
                               uint32_t heap_count,
                               void *pnext_chain) {
    VkBaseOutStructure *cur = (VkBaseOutStructure *)pnext_chain;
    while (cur && cur->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT) {
        cur = (VkBaseOutStructure *)cur->pNext;
    }
    if (!cur) return;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT *bud =
        (VkPhysicalDeviceMemoryBudgetPropertiesEXT *)cur;

    int dev = hami_vk_physdev_index(p);
    size_t limit = dev >= 0 ? hami_budget_of(dev) : 0;
    VkDeviceSize pod_budget = 0;
    if (limit > 0) {
        uint64_t others = hami_budget_used_by_others(dev);
        pod_budget = others < limit ? (VkDeviceSize)(limit - others) : 0;
    }
    for (uint32_t i = 0; i < heap_count && i < VK_MAX_MEMORY_HEAPS; ++i) {
        VkDeviceSize b = bud->heapBudget[i];
        if (limit > 0 && (heaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && b > pod_budget) {
            b = pod_budget;
        }
        if (b > heaps[i].size) b = heaps[i].size;
        /* VK_EXT_memory_budget requires a nonzero budget for every heap.
         * When other processes already use the whole limit, report a small
         * floor; allocations are still refused by the reservation path. */
        if (b == 0) b = heaps[i].size < (1ull << 20) ? heaps[i].size : (1ull << 20);
        if (b != bud->heapBudget[i]) {
            HAMI_TRACE("clamp_budget_pnext[%u] heapBudget %" PRIu64 " -> %" PRIu64,
                       (unsigned)i, (uint64_t)bud->heapBudget[i], (uint64_t)b);
            bud->heapBudget[i] = b;
        }
    }
}

VKAPI_ATTR void VKAPI_CALL
hami_vkGetPhysicalDeviceMemoryProperties2(VkPhysicalDevice p,
                                          VkPhysicalDeviceMemoryProperties2 *out) {
    hami_instance_dispatch_t d;
    if (hami_instance_snapshot_for(p, &d) != 0 || !d.GetPhysicalDeviceMemoryProperties2) return;
    d.GetPhysicalDeviceMemoryProperties2(p, out);
    clamp_heaps(p, &out->memoryProperties.memoryHeapCount,
                out->memoryProperties.memoryHeaps);
    clamp_budget_pnext(p, out->memoryProperties.memoryHeaps,
                       out->memoryProperties.memoryHeapCount,
                       out->pNext);
}
