#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

#include "../../src/vulkan/dispatch.h"

/* Budget-adapter stubs — real impl in src/vulkan/budget.c. */
size_t hami_budget_of(int dev) { (void)dev; return 1ull << 30; /* 1 GiB */ }
int    hami_budget_reserve(int dev, size_t size) { (void)dev; (void)size; return 1; }
void   hami_budget_release(int dev, size_t size) { (void)dev; (void)size; }

/* Stub the NVML UUID resolver — the real version calls into NVML/Vulkan
 * which aren't available in this unit test harness. Always report device 0. */
int hami_vk_physdev_index(VkPhysicalDevice p) { (void)p; return 0; }

/* Dispatchable handles start with the loader's dispatch table pointer. An
 * instance and its physical devices share it; these objects mimic that. */
typedef struct { void *loader_table; } fake_handle_t;
static int table_a, table_b;
static fake_handle_t inst_a = {&table_a}, phys_a = {&table_a};
static fake_handle_t inst_b = {&table_b};

static int g_calls_a = 0, g_calls_b = 0;

static void VKAPI_CALL next_a(VkPhysicalDevice p, VkPhysicalDeviceMemoryProperties *out) {
    assert(p == (VkPhysicalDevice)&phys_a);
    __atomic_add_fetch(&g_calls_a, 1, __ATOMIC_RELAXED);
    memset(out, 0, sizeof(*out));
    out->memoryHeapCount = 1;
    out->memoryHeaps[0].size = 8ull << 30;
    out->memoryHeaps[0].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
}

static void VKAPI_CALL next_b(VkPhysicalDevice p, VkPhysicalDeviceMemoryProperties *out) {
    (void)p;
    (void)out;
    __atomic_add_fetch(&g_calls_b, 1, __ATOMIC_RELAXED);
}

extern VKAPI_ATTR void VKAPI_CALL
hami_vkGetPhysicalDeviceMemoryProperties(VkPhysicalDevice p, VkPhysicalDeviceMemoryProperties *out);

static atomic_int g_stop = 0;

/* Creates and destroys the unrelated instance B while A is queried. */
static void *churn_b(void *arg) {
    (void)arg;
    while (!atomic_load(&g_stop)) {
        hami_instance_dispatch_t *d = hami_instance_register((VkInstance)&inst_b, NULL);
        d->GetPhysicalDeviceMemoryProperties = next_b;
        hami_instance_unregister((VkInstance)&inst_b);
    }
    return NULL;
}

int main(void) {
    hami_instance_dispatch_t *a = hami_instance_register((VkInstance)&inst_a, NULL);
    a->GetPhysicalDeviceMemoryProperties = next_a;
    /* B is registered last, so it is first in the registry list. */
    hami_instance_dispatch_t *b = hami_instance_register((VkInstance)&inst_b, NULL);
    b->GetPhysicalDeviceMemoryProperties = next_b;

    VkPhysicalDeviceMemoryProperties props;
    hami_vkGetPhysicalDeviceMemoryProperties((VkPhysicalDevice)&phys_a, &props);
    assert(g_calls_a == 1 && g_calls_b == 0);
    assert(props.memoryHeapCount == 1);
    assert(props.memoryHeaps[0].size == (1ull << 30));
    printf("ok: heap clamped to 1 GiB through the owning instance\n");

    hami_instance_unregister((VkInstance)&inst_b);
    pthread_t t;
    assert(pthread_create(&t, NULL, churn_b, NULL) == 0);
    for (int i = 0; i < 200000; i++) {
        hami_vkGetPhysicalDeviceMemoryProperties((VkPhysicalDevice)&phys_a, &props);
        assert(props.memoryHeaps[0].size == (1ull << 30));
    }
    atomic_store(&g_stop, 1);
    pthread_join(t, NULL);
    assert(g_calls_a == 200001 && g_calls_b == 0);
    printf("ok: queries stay on instance A while B is created and destroyed\n");
    return 0;
}
