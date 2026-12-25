#include <errno.h>
#include <stdint.h>
#include <time.h>

#include "include/hami_core_export.h"
#include "vulkan/dispatch.h"
#include "vulkan/physdev_index.h"

/* SM limit for Vulkan (#461): wait before each submit, as long as the watcher sets. */

static void wait_us(uint32_t us) {
    if (us == 0) return;
    struct timespec ts = {.tv_sec = us / 1000000, .tv_nsec = us % 1000000 * 1000};
    while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {
    }
}

/* A GPU not resolved at vkCreateDevice is resolved on submit; no wait until then. */
static int submit_cuda_dev(const hami_device_dispatch_t *d) {
    if (d->cuda_dev != HAMI_VK_TRANSIENT) return d->cuda_dev;
    int idx = hami_vk_physdev_index(d->physical);
    if (idx == HAMI_VK_TRANSIENT) return -1;
    if (hami_device_resolve_cuda_dev(d->handle, idx) && idx >= 0) hami_core_vk_device_resolved(idx);
    return idx;
}

/* Waits the longest delay among the group members in `mask` (bit i: device index i). */
static void wait_before_submit(const hami_device_dispatch_t *d, uint32_t mask) {
    uint32_t us = 0;
    if (d->group_count <= 1 || mask == 0) mask = 1;
    for (uint32_t i = 0; i < d->group_count && i < HAMI_VK_MAX_GROUP; i++) {
        if (!(mask & (1u << i))) continue;
        int dev = d->group[i] == d->physical ? submit_cuda_dev(d) : hami_vk_physdev_index(d->group[i]);
        if (dev < 0) continue;
        uint32_t member_us = hami_core_vk_submit_delay_us(dev);
        if (member_us > us) us = member_us;
    }
    wait_us(us);
}

/* Without VkDeviceGroupSubmitInfo (or with empty/zero masks) a batch runs on device index 0. */
static uint32_t submit_mask(uint32_t n, const VkSubmitInfo *s) {
    uint32_t mask = 0;
    if (!s) return 0;
    for (uint32_t i = 0; i < n; i++) {
        const VkBaseInStructure *p = (const VkBaseInStructure *)s[i].pNext;
        while (p && p->sType != VK_STRUCTURE_TYPE_DEVICE_GROUP_SUBMIT_INFO) p = p->pNext;
        if (!p) {
            mask |= 1;
            continue;
        }
        const VkDeviceGroupSubmitInfo *g = (const VkDeviceGroupSubmitInfo *)p;
        if (g->commandBufferCount == 0 || !g->pCommandBufferDeviceMasks) {
            mask |= 1;
            continue;
        }
        for (uint32_t j = 0; j < g->commandBufferCount; j++) {
            uint32_t m = g->pCommandBufferDeviceMasks[j];
            mask |= m ? m : 1;
        }
    }
    return mask;
}

/* A deviceMask of 0 selects every device in the group. */
static uint32_t submit2_mask(uint32_t n, const VkSubmitInfo2 *s) {
    uint32_t mask = 0;
    if (!s) return 0;
    for (uint32_t i = 0; i < n; i++) {
        if (s[i].commandBufferInfoCount == 0 || !s[i].pCommandBufferInfos) {
            continue;
        }
        for (uint32_t j = 0; j < s[i].commandBufferInfoCount; j++) {
            uint32_t m = s[i].pCommandBufferInfos[j].deviceMask;
            mask |= m ? m : UINT32_MAX;
        }
    }
    return mask;
}

VKAPI_ATTR VkResult VKAPI_CALL
hami_vkQueueSubmit(VkQueue queue, uint32_t submitCount,
                   const VkSubmitInfo *pSubmits, VkFence fence) {
    hami_device_dispatch_t d;
    if (hami_device_snapshot_for_queue(queue, &d) != 0 || !d.QueueSubmit)
        return VK_ERROR_DEVICE_LOST;
    if (submitCount > 0 && pSubmits != NULL) {
        wait_before_submit(&d, submit_mask(submitCount, pSubmits));
    }
    return d.QueueSubmit(queue, submitCount, pSubmits, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL
hami_vkQueueSubmit2(VkQueue queue, uint32_t submitCount,
                    const VkSubmitInfo2 *pSubmits, VkFence fence) {
    hami_device_dispatch_t d;
    if (hami_device_snapshot_for_queue(queue, &d) != 0 || !d.QueueSubmit2)
        return VK_ERROR_DEVICE_LOST;
    if (submitCount > 0 && pSubmits != NULL) {
        wait_before_submit(&d, submit2_mask(submitCount, pSubmits));
    }
    return d.QueueSubmit2(queue, submitCount, pSubmits, fence);
}
