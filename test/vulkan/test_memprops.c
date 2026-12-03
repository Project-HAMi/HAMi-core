#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>
#include <time.h>
#include <vulkan/vulkan.h>

#include "../../src/vulkan/dispatch.h"

/* Fails the test with a nonzero exit instead of assert(), so the checks
 * stay live when the test is built with NDEBUG. */
#define CHECK(cond, msg)                          \
    do {                                          \
        if (!(cond)) {                            \
            fprintf(stderr, "FAIL: %s\n", (msg)); \
            exit(1);                              \
        }                                         \
    } while (0)

/* Budget stubs; the real ones in src/vulkan/budget.c ask HAMi-core. */
size_t hami_budget_of(int dev) { (void)dev; return 1ull << 30; /* 1 GiB */ }
/* The pod's other processes already use 256 MiB of the limit. */
static uint64_t g_others = 256ull << 20;
uint64_t hami_budget_used_by_others(int dev) { (void)dev; return g_others; }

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
    CHECK(p == (VkPhysicalDevice)&phys_a, "next_a called with the physical device of instance A");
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

/* Reports an 8 GiB device-local heap with a 7 GiB budget and 512 MiB in use. */
static void VKAPI_CALL next_a2(VkPhysicalDevice p, VkPhysicalDeviceMemoryProperties2 *out) {
    CHECK(p == (VkPhysicalDevice)&phys_a, "next_a2 called with the physical device of instance A");
    memset(&out->memoryProperties, 0, sizeof(out->memoryProperties));
    out->memoryProperties.memoryHeapCount = 1;
    out->memoryProperties.memoryHeaps[0].size = 8ull << 30;
    out->memoryProperties.memoryHeaps[0].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
    for (VkBaseOutStructure *s = (VkBaseOutStructure *)out->pNext; s; s = s->pNext) {
        if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT) {
            VkPhysicalDeviceMemoryBudgetPropertiesEXT *b = (VkPhysicalDeviceMemoryBudgetPropertiesEXT *)s;
            b->heapBudget[0] = 7ull << 30;
            b->heapUsage[0] = 512ull << 20;
        }
    }
}

extern VKAPI_ATTR void VKAPI_CALL
hami_vkGetPhysicalDeviceMemoryProperties(VkPhysicalDevice p, VkPhysicalDeviceMemoryProperties *out);
extern VKAPI_ATTR void VKAPI_CALL
hami_vkGetPhysicalDeviceMemoryProperties2(VkPhysicalDevice p, VkPhysicalDeviceMemoryProperties2 *out);

static atomic_int g_stop = 0;
static atomic_int g_churn_cycles = 0;  /* completed register/unregister cycles of B */

/* Creates and destroys the unrelated instance B while A is queried. */
static void *churn_b(void *arg) {
    (void)arg;
    while (!atomic_load(&g_stop)) {
        hami_instance_dispatch_t *d = hami_instance_register((VkInstance)&inst_b, NULL);
        d->GetPhysicalDeviceMemoryProperties = next_b;
        hami_instance_unregister((VkInstance)&inst_b);
        atomic_fetch_add(&g_churn_cycles, 1);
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
    CHECK(g_calls_a == 1 && g_calls_b == 0, "query goes to the owning instance A only");
    CHECK(props.memoryHeapCount == 1, "one heap reported");
    CHECK(props.memoryHeaps[0].size == (1ull << 30), "heap clamped to 1 GiB");
    printf("ok: heap clamped to 1 GiB through the owning instance\n");

    /* The memory budget must stay within the reported heap size, and the
     * process's real usage must be passed through unchanged. */
    a->GetPhysicalDeviceMemoryProperties2 = next_a2;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT bud = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT,
    };
    VkPhysicalDeviceMemoryProperties2 props2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
        .pNext = &bud,
    };
    hami_vkGetPhysicalDeviceMemoryProperties2((VkPhysicalDevice)&phys_a, &props2);
    CHECK(props2.memoryProperties.memoryHeaps[0].size == (1ull << 30), "heap clamped to 1 GiB (Properties2)");
    CHECK(bud.heapBudget[0] == (768ull << 20), "heapBudget is the limit minus what other processes use");
    CHECK(bud.heapUsage[0] == (512ull << 20), "heapUsage passed through unchanged");
    printf("ok: heapBudget is 1 GiB limit minus 256 MiB used by others, heapUsage unchanged\n");

    /* Other processes already use the whole limit: the budget must stay
     * nonzero (VK_EXT_memory_budget), so a 1 MiB floor is reported. */
    g_others = 2ull << 30;
    hami_vkGetPhysicalDeviceMemoryProperties2((VkPhysicalDevice)&phys_a, &props2);
    CHECK(bud.heapBudget[0] == (1ull << 20), "heapBudget keeps a nonzero 1 MiB floor when the limit is used up");
    g_others = 256ull << 20;
    printf("ok: heapBudget stays nonzero when other processes use the whole limit\n");

    hami_instance_unregister((VkInstance)&inst_b);
    pthread_t t;
    CHECK(pthread_create(&t, NULL, churn_b, NULL) == 0, "start churn thread");
    /* Wait (bounded) until B is actually churning, so the queries below
     * really overlap with registry changes instead of relying on scheduling. */
    for (int spin = 0; atomic_load(&g_churn_cycles) == 0 && spin < 5000; spin++) usleep(1000);
    CHECK(atomic_load(&g_churn_cycles) > 0, "churn thread started within 5 s");
    int churn_before = atomic_load(&g_churn_cycles);
    /* Keep querying until B has been churned at least a few times while A is
     * queried, with a deadline, so a busy CI runner cannot make this flaky. */
    struct timespec t0, now;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int calls_before = __atomic_load_n(&g_calls_a, __ATOMIC_RELAXED);
    long queries = 0;
    for (int i = 0;; i++) {
        hami_vkGetPhysicalDeviceMemoryProperties((VkPhysicalDevice)&phys_a, &props);
        queries++;
        CHECK(props.memoryHeaps[0].size == (1ull << 30), "heap stays clamped during churn");
        if (i >= 200000 && atomic_load(&g_churn_cycles) - churn_before >= 100) break;
        clock_gettime(CLOCK_MONOTONIC, &now);
        CHECK(now.tv_sec - t0.tv_sec < 20, "churn made progress within 20 s");
    }
    int churn_during = atomic_load(&g_churn_cycles) - churn_before;
    atomic_store(&g_stop, 1);
    pthread_join(t, NULL);
    CHECK(churn_during > 0, "instance B was created and destroyed while A was queried");
    CHECK(g_calls_b == 0, "no query went to instance B");
    CHECK(__atomic_load_n(&g_calls_a, __ATOMIC_RELAXED) - calls_before == queries,
          "every query reached instance A once");
    printf("ok: queries stay on instance A while B is created and destroyed\n");
    return 0;
}
