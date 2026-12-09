/*
 * Copyright 2026 Project-HAMi Authors.
 *
 * Unit tests for the vkQueueSubmit hooks (#461): a submit waits for the
 * delay HAMi-core sets for the queue's GPU, then reaches the next layer
 * unchanged.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>

#include "../../src/vulkan/dispatch.h"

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
uint32_t hami_core_vk_submit_delay_us(int dev) {
    g_delay_calls++;
    g_delay_dev = dev;
    return g_delay_us;
}

static int g_next_calls;
static VkQueue g_next_queue;
static uint32_t g_next_count;
static const void *g_next_submits;
static VkFence g_next_fence;
static struct timespec g_next_at;

static void record(VkQueue q, uint32_t n, const void *s, VkFence f) {
    g_next_calls++;
    g_next_queue = q;
    g_next_count = n;
    g_next_submits = s;
    g_next_fence = f;
    clock_gettime(CLOCK_MONOTONIC, &g_next_at);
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

/* A dispatchable handle starts with the loader's dispatch table pointer, and
 * a queue shares its device's. */
static void *dev_a[1] = {(void *)0xa0}, *queue_a[1] = {(void *)0xa0};
static void *dev_b[1] = {(void *)0xb0}, *queue_b[1] = {(void *)0xb0};
static void *dev_c[1] = {(void *)0xc0}, *queue_c[1] = {(void *)0xc0};
static void *dev_d[1] = {(void *)0xd0}, *queue_d[1] = {(void *)0xd0};
static void *dev_e[1] = {(void *)0xe0}, *queue_e[1] = {(void *)0xe0};
static void *queue_unknown[1] = {(void *)0xf0};

static void reset(uint32_t delay_us) {
    g_delay_us = delay_us;
    g_delay_calls = 0;
    g_delay_dev = -1;
    g_next_calls = 0;
}

static double ms_since(const struct timespec *t0) {
    return (g_next_at.tv_sec - t0->tv_sec) * 1e3 + (g_next_at.tv_nsec - t0->tv_nsec) / 1e6;
}

static void add_device(void **dev, const char *submit2_name, int cuda_dev) {
    g_submit2_name = submit2_name;
    hami_device_dispatch_t *d = hami_device_register((VkDevice)dev, (VkPhysicalDevice)0x1, fake_gdpa);
    CHECK(d != NULL, "register device");
    d->cuda_dev = cuda_dev;
}

int main(void) {
    add_device(dev_a, "vkQueueSubmit2", 0);
    add_device(dev_b, "vkQueueSubmit2", 1);
    add_device(dev_c, NULL, 0);
    add_device(dev_d, "vkQueueSubmit2", -1);
    add_device(dev_e, "vkQueueSubmit2KHR", 0);

    VkSubmitInfo info = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO};
    VkSubmitInfo2 info2 = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    VkFence fence = (VkFence)(uintptr_t)0x77;
    struct timespec t0;

    reset(0);
    VkResult r = hami_vkQueueSubmit((VkQueue)queue_a, 1, &info, fence);
    CHECK(r == VK_ERROR_OUT_OF_HOST_MEMORY, "the next layer's result is returned");
    CHECK(g_next_calls == 1 && g_next_queue == (VkQueue)queue_a && g_next_count == 1 &&
              g_next_submits == &info && g_next_fence == fence,
          "the submit reaches the next layer unchanged");
    CHECK(g_delay_calls == 1 && g_delay_dev == 0, "the delay is asked for the queue's GPU");

    reset(30000);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    hami_vkQueueSubmit((VkQueue)queue_a, 1, &info, fence);
    CHECK(g_next_calls == 1 && ms_since(&t0) >= 30.0, "vkQueueSubmit waits for the delay first");

    reset(30000);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    r = hami_vkQueueSubmit2((VkQueue)queue_a, 1, &info2, fence);
    CHECK(r == VK_ERROR_OUT_OF_DEVICE_MEMORY && g_next_calls == 1 && g_next_submits == &info2,
          "vkQueueSubmit2 reaches the next layer unchanged");
    CHECK(ms_since(&t0) >= 30.0, "vkQueueSubmit2 waits for the delay first");

    reset(0);
    hami_vkQueueSubmit((VkQueue)queue_b, 1, &info, fence);
    CHECK(g_delay_dev == 1 && g_next_queue == (VkQueue)queue_b, "each queue uses its own device's GPU");

    reset(30000);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    hami_vkQueueSubmit((VkQueue)queue_d, 1, &info, fence);
    CHECK(g_delay_calls == 0 && g_next_calls == 1 && ms_since(&t0) < 20.0,
          "a GPU HAMi does not track is not delayed");

    reset(30000);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    hami_vkQueueSubmit((VkQueue)queue_a, 0, NULL, fence);
    CHECK(g_delay_calls == 0 && g_next_calls == 1 && ms_since(&t0) < 20.0,
          "a submit with no work, only a fence, is not delayed");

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

    printf("vulkan submit hook tests passed\n");
    return 0;
}
