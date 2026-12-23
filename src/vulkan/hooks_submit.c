#include <errno.h>
#include <stdint.h>
#include <time.h>

#include "include/hami_core_export.h"
#include "vulkan/dispatch.h"
#include "vulkan/physdev_index.h"

/* SM limit for Vulkan (#461): wait before each submit, as long as the watcher sets. */

static void wait_before_submit(int cuda_dev) {
    if (cuda_dev < 0) return;
    uint32_t us = hami_core_vk_submit_delay_us(cuda_dev);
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

VKAPI_ATTR VkResult VKAPI_CALL
hami_vkQueueSubmit(VkQueue queue, uint32_t submitCount,
                   const VkSubmitInfo *pSubmits, VkFence fence) {
    hami_device_dispatch_t d;
    if (hami_device_snapshot_for_queue(queue, &d) != 0 || !d.QueueSubmit)
        return VK_ERROR_DEVICE_LOST;
    if (submitCount > 0) wait_before_submit(submit_cuda_dev(&d));
    return d.QueueSubmit(queue, submitCount, pSubmits, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL
hami_vkQueueSubmit2(VkQueue queue, uint32_t submitCount,
                    const VkSubmitInfo2 *pSubmits, VkFence fence) {
    hami_device_dispatch_t d;
    if (hami_device_snapshot_for_queue(queue, &d) != 0 || !d.QueueSubmit2)
        return VK_ERROR_DEVICE_LOST;
    if (submitCount > 0) wait_before_submit(submit_cuda_dev(&d));
    return d.QueueSubmit2(queue, submitCount, pSubmits, fence);
}
