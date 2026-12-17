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
static int g_prune_calls = 0;
static int g_release_dev_calls = 0;
void hami_vk_prune_closed_exports(void) { g_prune_calls++; }
void hami_vk_release_device_memory(VkDevice d) {
    (void)d;
    g_release_dev_calls++;
}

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

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL next_gipa_no_create(VkInstance i, const char *name) {
    (void)i;
    (void)name;
    return NULL;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL next_gipa_no_destroy(VkInstance i, const char *name) {
    (void)i;
    if (strcmp(name, "vkCreateInstance") == 0) return (PFN_vkVoidFunction)next_create;
    return NULL;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL dummy_gdpa(VkDevice d, const char *name) {
    (void)d;
    (void)name;
    return NULL;
}

/* Exported by layer.c. */
VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(
    VkNegotiateLayerInterface *pVersionStruct);
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance, const char *pName);
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice device, const char *pName);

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

    /* NULL negotiation struct and NULL proc names must return cleanly. */
    CHECK(vkNegotiateLoaderLayerInterfaceVersion(NULL) == VK_ERROR_INITIALIZATION_FAILED,
          "negotiate(NULL) fails cleanly");
    CHECK(vkGetInstanceProcAddr(VK_NULL_HANDLE, NULL) == NULL,
          "vkGetInstanceProcAddr(NULL, NULL) returns NULL");
    CHECK(vkGetDeviceProcAddr(VK_NULL_HANDLE, NULL) == NULL,
          "vkGetDeviceProcAddr(NULL, NULL) returns NULL");

    /* vkCreateInstance NULL argument and missing-next-proc guards. */
    PFN_vkCreateInstance create_hook =
        (PFN_vkCreateInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
    CHECK(create_hook != NULL, "layer resolves vkCreateInstance");
    CHECK(create_hook(NULL, NULL, &out) == VK_ERROR_INITIALIZATION_FAILED,
          "vkCreateInstance(NULL createInfo) fails cleanly");

    VkLayerInstanceLink null_link = {0};
    VkLayerInstanceCreateInfo null_chain = {0};
    null_chain.sType = VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO;
    null_chain.function = VK_LAYER_LINK_INFO;
    null_chain.u.pLayerInfo = &null_link;
    VkInstanceCreateInfo bad_ci = {0};
    bad_ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    bad_ci.pNext = &null_chain;
    CHECK(create_hook(&bad_ci, NULL, NULL) == VK_ERROR_INITIALIZATION_FAILED,
          "vkCreateInstance(NULL out) fails cleanly");
    CHECK(create_hook(&bad_ci, NULL, &out) == VK_ERROR_INITIALIZATION_FAILED,
          "vkCreateInstance with null next_gipa fails cleanly");

    null_link.pfnNextGetInstanceProcAddr = next_gipa_no_create;
    null_chain.u.pLayerInfo = &null_link;
    CHECK(create_hook(&bad_ci, NULL, &out) == VK_ERROR_INITIALIZATION_FAILED,
          "vkCreateInstance with unresolved next vkCreateInstance fails cleanly");

    null_link.pfnNextGetInstanceProcAddr = next_gipa;
    null_chain.u.pLayerInfo = &null_link;
    bad_ci.enabledExtensionCount = 1;
    bad_ci.ppEnabledExtensionNames = NULL;
    CHECK(create_hook(&bad_ci, NULL, &out) == VK_ERROR_INITIALIZATION_FAILED,
          "vkCreateInstance with NULL extension list fails cleanly");

    /* Destroying VK_NULL_HANDLE must be a no-op per Vulkan spec. */
    int prune_before = g_prune_calls;
    destroy(VK_NULL_HANDLE, NULL);
    CHECK(g_prune_calls == prune_before, "vkDestroyInstance(VK_NULL_HANDLE) is a no-op");

    /* Destroying an instance whose next layer omitted vkDestroyInstance must not crash. */
    VkLayerInstanceLink nodestroy_link = {0};
    nodestroy_link.pfnNextGetInstanceProcAddr = next_gipa_no_destroy;
    VkLayerInstanceCreateInfo nodestroy_chain = {0};
    nodestroy_chain.sType = VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO;
    nodestroy_chain.function = VK_LAYER_LINK_INFO;
    nodestroy_chain.u.pLayerInfo = &nodestroy_link;
    VkApplicationInfo app11 = {0};
    app11.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app11.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ci11 = {0};
    ci11.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci11.pNext = &nodestroy_chain;
    ci11.pApplicationInfo = &app11;
    CHECK(create_hook(&ci11, NULL, &out) == VK_SUCCESS,
          "vkCreateInstance succeeds when next vkDestroyInstance is NULL");
    destroy(out, NULL);
    CHECK(g_prune_calls == prune_before + 1,
          "vkDestroyInstance still unregisters and prunes when next DestroyInstance is NULL");

    /* vkCreateDevice NULL guards and vkDestroyDevice(VK_NULL_HANDLE) no-op. */
    PFN_vkCreateDevice create_dev =
        (PFN_vkCreateDevice)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateDevice");
    CHECK(create_dev != NULL, "layer resolves vkCreateDevice");
    VkDevice dev_out = VK_NULL_HANDLE;
    CHECK(create_dev(VK_NULL_HANDLE, NULL, NULL, &dev_out) == VK_ERROR_INITIALIZATION_FAILED,
          "vkCreateDevice(NULL createInfo) fails cleanly");

    VkLayerDeviceLink dev_link = {0};
    VkLayerDeviceCreateInfo dev_chain = {0};
    dev_chain.sType = VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO;
    dev_chain.function = VK_LAYER_LINK_INFO;
    dev_chain.u.pLayerInfo = &dev_link;
    VkDeviceCreateInfo dev_ci = {0};
    dev_ci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dev_ci.pNext = &dev_chain;
    CHECK(create_dev(VK_NULL_HANDLE, &dev_ci, NULL, NULL) == VK_ERROR_INITIALIZATION_FAILED,
          "vkCreateDevice(NULL out) fails cleanly");
    dev_link.pfnNextGetInstanceProcAddr = next_gipa;
    dev_link.pfnNextGetDeviceProcAddr = NULL;
    dev_chain.u.pLayerInfo = &dev_link;
    CHECK(create_dev(VK_NULL_HANDLE, &dev_ci, NULL, &dev_out) == VK_ERROR_INITIALIZATION_FAILED,
          "vkCreateDevice with null next_gdpa fails cleanly");
    dev_link.pfnNextGetInstanceProcAddr = NULL;
    dev_link.pfnNextGetDeviceProcAddr = dummy_gdpa;
    dev_chain.u.pLayerInfo = &dev_link;
    CHECK(create_dev(VK_NULL_HANDLE, &dev_ci, NULL, &dev_out) == VK_ERROR_INITIALIZATION_FAILED,
          "vkCreateDevice with null next_gipa fails cleanly");

    PFN_vkDestroyDevice destroy_dev =
        (PFN_vkDestroyDevice)vkGetDeviceProcAddr(VK_NULL_HANDLE, "vkDestroyDevice");
    CHECK(destroy_dev != NULL, "layer resolves vkDestroyDevice");
    int release_before = g_release_dev_calls;
    destroy_dev(VK_NULL_HANDLE, NULL);
    CHECK(g_release_dev_calls == release_before, "vkDestroyDevice(VK_NULL_HANDLE) is a no-op");
    printf("ok: Vulkan layer entry points guard NULL pointers and VK_NULL_HANDLE\n");
    return 0;
}
