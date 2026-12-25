/*
 * Copyright 2026 Project-HAMi Authors.
 *
 * Unit tests for the vkQueueSubmit hooks (#461).
 */
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>

#include "../../src/vulkan/dispatch.h"
#include "../../src/vulkan/physdev_index.h"

#define CHECK(cond, msg)                          \
    do {                                          \
        if (!(cond)) {                            \
            fprintf(stderr, "FAIL: %s\n", (msg)); \
            exit(1);                              \
        }                                         \
    } while (0)

VKAPI_ATTR VkResult VKAPI_CALL hami_vkQueueSubmit(VkQueue, uint32_t, const VkSubmitInfo *, VkFence);
VKAPI_ATTR VkResult VKAPI_CALL hami_vkQueueSubmit2(VkQueue, uint32_t, const VkSubmitInfo2 *, VkFence);

/* HAMi-core's delay; records the GPU it is asked about. */
static uint32_t g_delay_us;
static int g_delay_calls;
static int g_delay_dev;
static uint32_t g_delay_devs;  /* bit per GPU asked about */
/* Device group member: physical device MEMBER_PHYS is GPU MEMBER_DEV, which waits g_member_delay_us. */
#define MEMBER_PHYS ((VkPhysicalDevice)0x2)
#define MEMBER_DEV 5
static uint32_t g_member_delay_us;
uint32_t hami_core_vk_submit_delay_us(int dev) {
    g_delay_calls++;
    g_delay_dev = dev;
    g_delay_devs |= 1u << dev;
    return dev == MEMBER_DEV ? g_member_delay_us : g_delay_us;
}

/* GPU lookup for a device created before its GPU was resolved. */
static int g_resolve_result = HAMI_VK_TRANSIENT;
static int g_resolve_calls;
int hami_vk_physdev_index(VkPhysicalDevice p) {
    if (p == MEMBER_PHYS) return MEMBER_DEV;
    g_resolve_calls++;
    return g_resolve_result;
}
static int g_resolved_calls;
static int g_resolved_dev = -1;
void hami_core_vk_device_resolved(int dev) {
    g_resolved_calls++;
    g_resolved_dev = dev;
}

/* Records the wait instead of sleeping; g_interrupts calls return EINTR. */
static int g_sleeps;
static int g_interrupts;
static int64_t g_slept_us;
int nanosleep(const struct timespec *req, struct timespec *rem) {
    int64_t us = (int64_t)req->tv_sec * 1000000 + req->tv_nsec / 1000;
    g_sleeps++;
    if (g_interrupts > 0) {
        g_interrupts--;
        g_slept_us += us - us / 2;
        rem->tv_sec = (us / 2) / 1000000;
        rem->tv_nsec = (us / 2) % 1000000 * 1000;
        errno = EINTR;
        return -1;
    }
    g_slept_us += us;
    return 0;
}

static int g_next_calls;
static VkQueue g_next_queue;
static uint32_t g_next_count;
static const void *g_next_submits;
static VkFence g_next_fence;
static int64_t g_slept_before_next;

static void record(VkQueue q, uint32_t n, const void *s, VkFence f) {
    g_next_calls++;
    g_next_queue = q;
    g_next_count = n;
    g_next_submits = s;
    g_next_fence = f;
    g_slept_before_next = g_slept_us;
}
static VkResult VKAPI_CALL next_submit(VkQueue q, uint32_t n, const VkSubmitInfo *s, VkFence f) {
    record(q, n, s, f);
    return VK_ERROR_OUT_OF_HOST_MEMORY;
}
static VkResult VKAPI_CALL next_submit2(VkQueue q, uint32_t n, const VkSubmitInfo2 *s, VkFence f) {
    record(q, n, s, f);
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
}

/* Which name the next layer answers for vkQueueSubmit2, or NULL. */
static const char *g_submit2_name;
static PFN_vkVoidFunction VKAPI_CALL fake_gdpa(VkDevice d, const char *name) {
    (void)d;
    if (strcmp(name, "vkQueueSubmit") == 0) return (PFN_vkVoidFunction)next_submit;
    if (g_submit2_name && strcmp(name, g_submit2_name) == 0) return (PFN_vkVoidFunction)next_submit2;
    return NULL;
}

/* A queue shares its device's loader dispatch pointer. */
static void *dev_a[1] = {(void *)0xa0}, *queue_a[1] = {(void *)0xa0};
static void *dev_b[1] = {(void *)0xb0}, *queue_b[1] = {(void *)0xb0};
static void *dev_c[1] = {(void *)0xc0}, *queue_c[1] = {(void *)0xc0};
static void *dev_d[1] = {(void *)0xd0}, *queue_d[1] = {(void *)0xd0};
static void *dev_e[1] = {(void *)0xe0}, *queue_e[1] = {(void *)0xe0};
static void *dev_f[1] = {(void *)0xf1}, *queue_f[1] = {(void *)0xf1};
static void *dev_g[1] = {(void *)0xf2};
static void *dev_h[1] = {(void *)0xf3}, *queue_h[1] = {(void *)0xf3};
static void *dev_i[1] = {(void *)0xf4}, *queue_i[1] = {(void *)0xf4};
static void *dev_j[1] = {(void *)0xf5}, *queue_j[1] = {(void *)0xf5};
static void *queue_unknown[1] = {(void *)0xf0};

static void reset(uint32_t delay_us) {
    g_delay_us = delay_us;
    g_delay_calls = 0;
    g_delay_dev = -1;
    g_delay_devs = 0;
    g_member_delay_us = 0;
    g_next_calls = 0;
    g_sleeps = 0;
    g_interrupts = 0;
    g_slept_us = 0;
    g_slept_before_next = -1;
}

static hami_device_dispatch_t *add_device(void **dev, const char *submit2_name, int cuda_dev) {
    g_submit2_name = submit2_name;
    hami_device_dispatch_t *d = hami_device_register((VkDevice)dev, (VkPhysicalDevice)0x1, fake_gdpa);
    CHECK(d != NULL, "register device");
    d->cuda_dev = cuda_dev;
    return d;
}

int main(void) {
    add_device(dev_a, "vkQueueSubmit2", 0);
    add_device(dev_b, "vkQueueSubmit2", 1);
    add_device(dev_c, NULL, 0);
    add_device(dev_d, "vkQueueSubmit2", -1);
    add_device(dev_e, "vkQueueSubmit2KHR", 0);
    add_device(dev_f, "vkQueueSubmit2", 3);
    add_device(dev_g, "vkQueueSubmit2", 4);
    add_device(dev_h, "vkQueueSubmit2", HAMI_VK_TRANSIENT);
    /* A device group: the creator (GPU 0) is index 0, MEMBER_PHYS index 1. */
    hami_device_dispatch_t *grp = add_device(dev_i, "vkQueueSubmit2", 0);
    grp->group_count = 2;
    grp->group[1] = MEMBER_PHYS;
    hami_device_dispatch_t *grp_transient = add_device(dev_j, "vkQueueSubmit2", HAMI_VK_TRANSIENT);
    grp_transient->group_count = 2;
    grp_transient->group[1] = MEMBER_PHYS;

    VkSubmitInfo info = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO};
    VkSubmitInfo2 info2 = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    VkFence fence = (VkFence)(uintptr_t)0x77;

    reset(0);
    VkResult r = hami_vkQueueSubmit((VkQueue)queue_a, 1, &info, fence);
    CHECK(r == VK_ERROR_OUT_OF_HOST_MEMORY, "the next layer's result is returned");
    CHECK(g_next_calls == 1 && g_next_queue == (VkQueue)queue_a && g_next_count == 1 &&
              g_next_submits == &info && g_next_fence == fence,
          "the submit reaches the next layer unchanged");
    CHECK(g_delay_calls == 1 && g_delay_dev == 0, "the delay is asked for the queue's GPU");
    CHECK(g_sleeps == 0, "no delay, no wait");

    reset(30000);
    hami_vkQueueSubmit((VkQueue)queue_a, 1, &info, fence);
    CHECK(g_next_calls == 1 && g_sleeps == 1 && g_slept_before_next == 30000,
          "vkQueueSubmit waits for the delay first");

    reset(1500000);
    hami_vkQueueSubmit((VkQueue)queue_a, 1, &info, fence);
    CHECK(g_slept_before_next == 1500000, "a delay over a second is waited in full");

    reset(30000);
    g_interrupts = 2;
    hami_vkQueueSubmit((VkQueue)queue_a, 1, &info, fence);
    CHECK(g_sleeps == 3 && g_slept_before_next == 30000,
          "an interrupted wait goes on with the time left");

    reset(30000);
    r = hami_vkQueueSubmit2((VkQueue)queue_a, 1, &info2, fence);
    CHECK(r == VK_ERROR_OUT_OF_DEVICE_MEMORY && g_next_calls == 1 && g_next_submits == &info2,
          "vkQueueSubmit2 reaches the next layer unchanged");
    CHECK(g_sleeps == 1 && g_slept_before_next == 30000, "vkQueueSubmit2 waits for the delay first");

    reset(0);
    hami_vkQueueSubmit((VkQueue)queue_b, 1, &info, fence);
    CHECK(g_delay_dev == 1 && g_next_queue == (VkQueue)queue_b, "each queue uses its own device's GPU");

    reset(30000);
    hami_vkQueueSubmit((VkQueue)queue_d, 1, &info, fence);
    CHECK(g_delay_calls == 0 && g_next_calls == 1 && g_sleeps == 0,
          "a GPU HAMi does not track is not delayed");

    reset(30000);
    hami_vkQueueSubmit((VkQueue)queue_a, 0, NULL, fence);
    CHECK(g_delay_calls == 0 && g_next_calls == 1 && g_sleeps == 0,
          "a submit with no work, only a fence, is not delayed");

    reset(30000);
    hami_vkQueueSubmit((VkQueue)queue_h, 1, &info, fence);
    CHECK(g_resolve_calls == 1 && g_delay_calls == 0 && g_sleeps == 0 && g_next_calls == 1 &&
              g_resolved_calls == 0,
          "a GPU not resolved yet is looked up again, and the submit is not delayed");
    g_resolve_result = 2;
    reset(30000);
    hami_vkQueueSubmit2((VkQueue)queue_h, 1, &info2, fence);
    CHECK(g_delay_dev == 2 && g_slept_before_next == 30000, "once resolved, the submit waits for its GPU");
    CHECK(g_resolved_calls == 1 && g_resolved_dev == 2, "HAMi-core is told of the resolved GPU");
    reset(30000);
    hami_vkQueueSubmit((VkQueue)queue_h, 1, &info, fence);
    CHECK(g_resolve_calls == 2 && g_resolved_calls == 1 && g_delay_dev == 2,
          "a resolved GPU is not looked up again");

    /* The next layer frees the device before the layer unregisters it. */
    dev_g[0] = queue_f[0];
    reset(0);
    hami_vkQueueSubmit((VkQueue)queue_f, 1, &info, fence);
    CHECK(g_delay_dev == 3, "a queue is matched without reading another device's handle");

    reset(0);
    CHECK(hami_vkQueueSubmit((VkQueue)queue_unknown, 1, &info, fence) == VK_ERROR_DEVICE_LOST &&
              g_next_calls == 0,
          "a queue of an unknown device fails");

    reset(0);
    CHECK(hami_vkQueueSubmit2((VkQueue)queue_c, 1, &info2, fence) == VK_ERROR_DEVICE_LOST &&
              g_next_calls == 0,
          "vkQueueSubmit2 fails on a device without it");

    reset(0);
    CHECK(hami_vkQueueSubmit2((VkQueue)queue_e, 1, &info2, fence) == VK_ERROR_OUT_OF_DEVICE_MEMORY &&
              g_next_calls == 1,
          "vkQueueSubmit2KHR stands in for vkQueueSubmit2");

    uint32_t member_only = 0x2, both = 0x3;
    VkDeviceGroupSubmitInfo group_info = {.sType = VK_STRUCTURE_TYPE_DEVICE_GROUP_SUBMIT_INFO,
                                          .commandBufferCount = 1,
                                          .pCommandBufferDeviceMasks = &member_only};
    VkSubmitInfo group_submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .pNext = &group_info,
                                 .commandBufferCount = 1};
    reset(0);
    g_member_delay_us = 40000;
    hami_vkQueueSubmit((VkQueue)queue_i, 1, &group_submit, fence);
    CHECK(g_delay_devs == 1u << MEMBER_DEV && g_slept_before_next == 40000,
          "a submit to one group member waits for that member's GPU");

    reset(10000);
    g_member_delay_us = 40000;
    group_info.pCommandBufferDeviceMasks = &both;
    hami_vkQueueSubmit((VkQueue)queue_i, 1, &group_submit, fence);
    CHECK(g_delay_devs == (1u | 1u << MEMBER_DEV) && g_sleeps == 1 && g_slept_before_next == 40000,
          "a submit to several members waits once, for the longest delay");

    reset(10000);
    g_member_delay_us = 40000;
    hami_vkQueueSubmit((VkQueue)queue_i, 1, &info, fence);
    CHECK(g_delay_devs == 1u && g_slept_before_next == 10000,
          "without VkDeviceGroupSubmitInfo a group submit runs on device index 0");

    VkCommandBufferSubmitInfo cb = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    VkSubmitInfo2 group_submit2 = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
                                   .commandBufferInfoCount = 1, .pCommandBufferInfos = &cb};
    reset(10000);
    g_member_delay_us = 40000;
    hami_vkQueueSubmit2((VkQueue)queue_i, 1, &group_submit2, fence);
    CHECK(g_delay_devs == (1u | 1u << MEMBER_DEV) && g_slept_before_next == 40000,
          "a deviceMask of 0 runs on every member");

    reset(10000);
    g_member_delay_us = 40000;
    cb.deviceMask = 0x1;
    hami_vkQueueSubmit2((VkQueue)queue_i, 1, &group_submit2, fence);
    CHECK(g_delay_devs == 1u && g_slept_before_next == 10000, "vkQueueSubmit2 waits only for the masked members");

    reset(0);
    g_member_delay_us = 40000;
    g_resolve_result = HAMI_VK_TRANSIENT;
    int resolves = g_resolve_calls, resolved = g_resolved_calls;
    group_info.pCommandBufferDeviceMasks = &member_only;
    hami_vkQueueSubmit((VkQueue)queue_j, 1, &group_submit, fence);
    CHECK(g_delay_devs == 1u << MEMBER_DEV && g_slept_before_next == 40000 && g_resolve_calls == resolves &&
              g_resolved_calls == resolved,
          "a group whose creator is not resolved yet waits for the member a submit selects");

    /* NULL output pointer in queue snapshot helper must return -1 cleanly. */
    CHECK(hami_device_snapshot_for_queue((VkQueue)queue_a, NULL) == -1,
          "hami_device_snapshot_for_queue rejects NULL out");

    /* NULL pSubmits with submitCount > 0 must forward without crashing. */
    reset(30000);
    hami_vkQueueSubmit((VkQueue)queue_a, 1, NULL, fence);
    CHECK(g_delay_calls == 0 && g_sleeps == 0 && g_next_calls == 1,
          "vkQueueSubmit forwards NULL pSubmits without crashing");

    reset(30000);
    hami_vkQueueSubmit2((VkQueue)queue_a, 1, NULL, fence);
    CHECK(g_delay_calls == 0 && g_sleeps == 0 && g_next_calls == 1,
          "vkQueueSubmit2 forwards NULL pSubmits without crashing");

    /* NULL device-mask / command-buffer arrays must not crash and default to device 0. */
    VkDeviceGroupSubmitInfo null_masks = {.sType = VK_STRUCTURE_TYPE_DEVICE_GROUP_SUBMIT_INFO,
                                          .commandBufferCount = 1,
                                          .pCommandBufferDeviceMasks = NULL};
    VkSubmitInfo null_masks_submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .pNext = &null_masks,
                                      .commandBufferCount = 1};
    reset(10000);
    g_member_delay_us = 40000;
    hami_vkQueueSubmit((VkQueue)queue_i, 1, &null_masks_submit, fence);
    CHECK(g_delay_devs == 1u && g_slept_before_next == 10000 && g_next_calls == 1,
          "NULL pCommandBufferDeviceMasks defaults safely to device 0");

    VkSubmitInfo2 null_cb_submit2 = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
                                     .commandBufferInfoCount = 1,
                                     .pCommandBufferInfos = NULL};
    reset(10000);
    g_member_delay_us = 40000;
    hami_vkQueueSubmit2((VkQueue)queue_i, 1, &null_cb_submit2, fence);
    CHECK(g_delay_devs == 1u && g_slept_before_next == 10000 && g_next_calls == 1,
          "NULL pCommandBufferInfos defaults safely to device 0");

    /* A batch with empty or zero VkDeviceGroupSubmitInfo masks still targets device 0
     * alongside another batch targeting a different group member. */
    uint32_t zero_mask = 0;
    VkDeviceGroupSubmitInfo zero_group = {.sType = VK_STRUCTURE_TYPE_DEVICE_GROUP_SUBMIT_INFO,
                                          .commandBufferCount = 1,
                                          .pCommandBufferDeviceMasks = &zero_mask};
    VkSubmitInfo mixed_submits[2] = {
        {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .pNext = &zero_group, .commandBufferCount = 1},
        {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .pNext = &group_info, .commandBufferCount = 1},
    };
    reset(50000);
    g_member_delay_us = 10000;
    hami_vkQueueSubmit((VkQueue)queue_i, 2, mixed_submits, fence);
    CHECK(g_delay_devs == (1u | 1u << MEMBER_DEV) && g_slept_before_next == 50000,
          "zero device mask still charges device 0 alongside another member batch");

    printf("vulkan submit hook tests passed\n");
    return 0;
}
