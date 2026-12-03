#include <dlfcn.h>
#include <stdio.h>
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

typedef VkResult (VKAPI_PTR *PFN_negotiate)(VkNegotiateLayerInterface *);

/* Fails the test with a nonzero exit instead of assert(), so the checks
 * stay live when the test is built with NDEBUG. */
#define CHECK(cond, msg)                          \
    do {                                          \
        if (!(cond)) {                            \
            fprintf(stderr, "FAIL: %s\n", (msg)); \
            return 1;                             \
        }                                         \
    } while (0)

/* Loads the layer the way the Vulkan loader does and checks that it
 * negotiates interface version 2 and hands back both proc-address hooks. */
int main(int argc, char **argv) {
    CHECK(argc == 2, "usage: test_layer <layer .so>");
    /* The layer links libvgpu.so, which needs the NVIDIA driver library. */
    if (!dlopen("libcuda.so.1", RTLD_LAZY)) {
        printf("skip: no NVIDIA driver\n");
        return 77;
    }
    void *h = dlopen(argv[1], RTLD_NOW);
    CHECK(h != NULL, "dlopen layer");
    PFN_negotiate fn =
        (PFN_negotiate)dlsym(h, "vkNegotiateLoaderLayerInterfaceVersion");
    CHECK(fn != NULL, "dlsym vkNegotiateLoaderLayerInterfaceVersion");

    VkNegotiateLayerInterface iface = {0};
    iface.sType = LAYER_NEGOTIATE_INTERFACE_STRUCT;
    iface.loaderLayerInterfaceVersion = 2;
    CHECK(fn(&iface) == VK_SUCCESS, "negotiate returns VK_SUCCESS");
    CHECK(iface.loaderLayerInterfaceVersion == 2, "interface version 2");
    CHECK(iface.pfnGetInstanceProcAddr != NULL, "GetInstanceProcAddr set");
    CHECK(iface.pfnGetDeviceProcAddr != NULL, "GetDeviceProcAddr set");

    /* The loader resolves the Enumerate functions with a NULL instance
     * before any instance exists; they must not come back NULL. */
    CHECK(iface.pfnGetInstanceProcAddr(VK_NULL_HANDLE,
              "vkEnumerateInstanceExtensionProperties") != NULL,
          "resolve vkEnumerateInstanceExtensionProperties");
    CHECK(iface.pfnGetInstanceProcAddr(VK_NULL_HANDLE,
              "vkEnumerateInstanceLayerProperties") != NULL,
          "resolve vkEnumerateInstanceLayerProperties");
    printf("ok: layer negotiates interface version 2\n");
    return 0;
}
