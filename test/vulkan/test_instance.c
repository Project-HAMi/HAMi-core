#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

/* Fails the test with a nonzero exit instead of assert(), so the checks
 * stay live when the test is built with NDEBUG. */
#define CHECK(cond, msg)                          \
    do {                                          \
        if (!(cond)) {                            \
            fprintf(stderr, "FAIL: %s\n", (msg)); \
            exit(1);                              \
        }                                         \
    } while (0)

/* The test links with -Wl,--wrap=malloc, so malloc calls made by layer.c
 * and dispatch.c come here; libc's own allocations are not affected. */
void *__real_malloc(size_t size);
static int g_fail_next_malloc = 0;
void *__wrap_malloc(size_t size) {
    if (g_fail_next_malloc) {
        g_fail_next_malloc = 0;
        return NULL;
    }
    return __real_malloc(size);
}

/* Hooks from the other layer sources; vkCreateInstance never calls them. */
VKAPI_ATTR VkResult VKAPI_CALL hami_vkAllocateMemory(VkDevice d, const VkMemoryAllocateInfo *i,
                                                     const VkAllocationCallbacks *a, VkDeviceMemory *m) {
    (void)d; (void)i; (void)a; (void)m;
    return VK_ERROR_INITIALIZATION_FAILED;
}
VKAPI_ATTR void VKAPI_CALL hami_vkFreeMemory(VkDevice d, VkDeviceMemory m, const VkAllocationCallbacks *a) {
    (void)d; (void)m; (void)a;
}
VKAPI_ATTR VkResult VKAPI_CALL hami_vkGetMemoryFdKHR(VkDevice d, const VkMemoryGetFdInfoKHR *i, int *fd) {
    (void)d; (void)i; (void)fd;
    return VK_ERROR_INITIALIZATION_FAILED;
}
VKAPI_ATTR void VKAPI_CALL hami_vkGetPhysicalDeviceMemoryProperties(VkPhysicalDevice p,
                                                                    VkPhysicalDeviceMemoryProperties *o) {
    (void)p; (void)o;
}
VKAPI_ATTR void VKAPI_CALL hami_vkGetPhysicalDeviceMemoryProperties2(VkPhysicalDevice p,
                                                                     VkPhysicalDeviceMemoryProperties2 *o) {
    (void)p; (void)o;
}
void hami_vk_prune_closed_exports(void) {}
void hami_vk_release_device_memory(VkDevice d) { (void)d; }

/* A dispatchable handle starts with the loader's dispatch table pointer. */
typedef struct { void *loader_table; } fake_handle_t;
static int table;
static fake_handle_t inst = {&table};

static int g_create_calls = 0;
static uint32_t g_seen_count = 0;
static const char *g_seen_last = NULL;

static VKAPI_ATTR VkResult VKAPI_CALL next_create(const VkInstanceCreateInfo *ci,
                                                  const VkAllocationCallbacks *a, VkInstance *out) {
    (void)a;
    g_create_calls++;
    g_seen_count = ci->enabledExtensionCount;
    g_seen_last = g_seen_count ? ci->ppEnabledExtensionNames[g_seen_count - 1] : NULL;
    *out = (VkInstance)&inst;
    return VK_SUCCESS;
}

static int g_destroy_calls = 0;
static VKAPI_ATTR void VKAPI_CALL next_destroy(VkInstance i, const VkAllocationCallbacks *a) {
    (void)a;
    CHECK(i == (VkInstance)&inst, "the created instance is destroyed");
    g_destroy_calls++;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL next_gipa(VkInstance i, const char *name) {
    (void)i;
    if (strcmp(name, "vkCreateInstance") == 0) return (PFN_vkVoidFunction)next_create;
    if (strcmp(name, "vkDestroyInstance") == 0) return (PFN_vkVoidFunction)next_destroy;
    return NULL;
}

/* Exported by layer.c. */
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance, const char *pName);

/* Calls the layer's vkCreateInstance the way the loader does, for a
 * Vulkan 1.0 application that enables only
 * VK_KHR_external_memory_capabilities, so the layer has to add
 * VK_KHR_get_physical_device_properties2. */
static VkResult create(VkInstance *out) {
    VkLayerInstanceLink link = {0};
    link.pfnNextGetInstanceProcAddr = next_gipa;
    VkLayerInstanceCreateInfo chain = {0};
    chain.sType = VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO;
    chain.function = VK_LAYER_LINK_INFO;
    chain.u.pLayerInfo = &link;
    VkApplicationInfo app = {0};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_0;
    const char *exts[] = {"VK_KHR_external_memory_capabilities"};
    VkInstanceCreateInfo ci = {0};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pNext = &chain;
    ci.pApplicationInfo = &app;
    ci.enabledExtensionCount = 1;
    ci.ppEnabledExtensionNames = exts;
    PFN_vkCreateInstance hook = (PFN_vkCreateInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
    CHECK(hook != NULL, "layer resolves vkCreateInstance");
    return hook(&ci, NULL, out);
}

int main(void) {
    /* The extension list cannot be allocated: the layer must fail the
     * call and must not create the instance below it without the
     * extension, since the heap could then not be clamped. */
    VkInstance out = VK_NULL_HANDLE;
    g_fail_next_malloc = 1;
    VkResult r = create(&out);
    CHECK(g_fail_next_malloc == 0, "the layer asked for memory for the extension list");
    CHECK(r == VK_ERROR_OUT_OF_HOST_MEMORY, "failed allocation returns VK_ERROR_OUT_OF_HOST_MEMORY");
    CHECK(g_create_calls == 0, "no instance is created below the layer");
    printf("ok: a failed extension list allocation fails vkCreateInstance\n");

    /* Normal case: the layer appends the extension and creates the instance. */
    r = create(&out);
    CHECK(r == VK_SUCCESS, "vkCreateInstance succeeds");
    CHECK(g_create_calls == 1, "the instance is created once");
    CHECK(g_seen_count == 2, "one extension is added");
    CHECK(g_seen_last && strcmp(g_seen_last, "VK_KHR_get_physical_device_properties2") == 0,
          "VK_KHR_get_physical_device_properties2 is added");
    PFN_vkDestroyInstance destroy = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(out, "vkDestroyInstance");
    CHECK(destroy != NULL, "layer resolves vkDestroyInstance");
    destroy(out, NULL);
    CHECK(g_destroy_calls == 1, "vkDestroyInstance reaches the driver");
    printf("ok: a Vulkan 1.0 instance gets VK_KHR_get_physical_device_properties2\n");
    return 0;
}
