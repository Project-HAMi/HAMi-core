#include <errno.h>
#include <stdint.h>
#include <time.h>

#include "include/hami_core_export.h"
#include "vulkan/dispatch.h"
#include "vulkan/physdev_index.h"

/* SM limit for Vulkan work (#461). A submit carries no grid size to charge
 * against the CUDA token bucket, so the layer waits before handing work to
 * the driver instead. HAMi-core's utilization watcher sets the wait per GPU
 * from the pod's measured SM utilization; it is 0 on a GPU without a limit.
 * One long submit cannot be cut short, so an application that puts a whole
 * frame in one submit is paced per frame. */

static void wait_before_submit(int cuda_dev) {
    if (cuda_dev < 0) return;
    uint32_t us = hami_core_vk_submit_delay_us(cuda_dev);
    if (us == 0) return;
    struct timespec ts = {.tv_sec = us / 1000000, .tv_nsec = (long)(us % 1000000) * 1000};
    while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {
    }
}

/* A device created while its GPU could not be resolved yet is resolved again
 * on submit, so the limit applies once the GPU is known. Until then the
 * submit is not delayed. */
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
