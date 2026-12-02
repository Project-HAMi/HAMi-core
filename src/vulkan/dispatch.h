#ifndef SRC_VULKAN_DISPATCH_H_
#define SRC_VULKAN_DISPATCH_H_

#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

/* The loader's dispatch table pointer, stored at the start of every
 * dispatchable handle. An instance and the physical devices enumerated
 * from it share the same value, which is how a physical device is mapped
 * back to the instance that owns it. */
static inline void *hami_dispatch_key(const void *handle) {
    return handle ? *(void *const *)handle : NULL;
}

typedef struct hami_instance_dispatch {
    VkInstance handle;
    void *key;  /* hami_dispatch_key(handle) */
    PFN_vkGetInstanceProcAddr next_gipa;
    PFN_vkDestroyInstance DestroyInstance;
    PFN_vkEnumeratePhysicalDevices EnumeratePhysicalDevices;
    PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties;
    PFN_vkGetPhysicalDeviceMemoryProperties2 GetPhysicalDeviceMemoryProperties2;
    PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties;
    PFN_vkEnumerateDeviceLayerProperties EnumerateDeviceLayerProperties;
    struct hami_instance_dispatch *next;
} hami_instance_dispatch_t;

typedef struct hami_device_dispatch {
    VkDevice handle;
    VkPhysicalDevice physical;
    PFN_vkGetDeviceProcAddr next_gdpa;
    PFN_vkDestroyDevice DestroyDevice;
    PFN_vkAllocateMemory AllocateMemory;
    PFN_vkFreeMemory FreeMemory;
    struct hami_device_dispatch *next;
} hami_device_dispatch_t;

hami_instance_dispatch_t *hami_instance_lookup(VkInstance inst);
hami_instance_dispatch_t *hami_instance_register(VkInstance inst, PFN_vkGetInstanceProcAddr gipa);
void hami_instance_unregister(VkInstance inst);

/* Copies the dispatch of the instance that owns physical device `phys`
 * into *out under the registry lock. Instance-level function pointers may
 * only be called with their own instance or its children, so hooks that
 * take a VkPhysicalDevice must use this instead of an arbitrary instance.
 * Returns 0 when the owner is registered, -1 otherwise. */
int hami_instance_snapshot_for(VkPhysicalDevice phys, hami_instance_dispatch_t *out);

hami_device_dispatch_t *hami_device_lookup(VkDevice dev);
hami_device_dispatch_t *hami_device_register(VkDevice dev, VkPhysicalDevice phys, PFN_vkGetDeviceProcAddr gdpa);
void hami_device_unregister(VkDevice dev);

#endif  // SRC_VULKAN_DISPATCH_H_
