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
    PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties;
    PFN_vkGetPhysicalDeviceMemoryProperties2 GetPhysicalDeviceMemoryProperties2;
    PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties;
    PFN_vkEnumerateDeviceLayerProperties EnumerateDeviceLayerProperties;
    struct hami_instance_dispatch *next;
} hami_instance_dispatch_t;

/* Most GPUs a logical device of a device group can span (VK_MAX_DEVICE_GROUP_SIZE). */
#define HAMI_VK_MAX_GROUP 32

typedef struct hami_device_dispatch {
    VkDevice handle;
    /* hami_dispatch_key(handle), read at registration: a device the next
     * layer has already destroyed must not be read to match a queue. */
    void *key;
    VkPhysicalDevice physical;
    /* The physical devices the logical device spans: just `physical`, or the
     * members of VkDeviceGroupDeviceCreateInfo. Allocations are charged on
     * every member. */
    uint32_t group_count;
    VkPhysicalDevice group[HAMI_VK_MAX_GROUP];
    /* Bit i set: memory type i lives in a device-local heap (VRAM) and is
     * charged against the pod limit. Host-memory types are system RAM. */
    uint32_t vram_type_mask;
    PFN_vkGetDeviceProcAddr next_gdpa;
    PFN_vkDestroyDevice DestroyDevice;
    PFN_vkAllocateMemory AllocateMemory;
    PFN_vkFreeMemory FreeMemory;
    PFN_vkGetMemoryFdKHR GetMemoryFdKHR;  /* NULL unless VK_KHR_external_memory_fd is enabled */
    PFN_vkQueueSubmit QueueSubmit;
    PFN_vkQueueSubmit2 QueueSubmit2;      /* NULL unless Vulkan 1.3 or VK_KHR_synchronization2 */
    /* CUDA ordinal of `physical` for the SM limit, -1 when HAMi does not
     * track that GPU, or HAMI_VK_TRANSIENT until it can be resolved. Set
     * before the device is handed to the application. */
    int cuda_dev;
    struct hami_device_dispatch *next;
} hami_device_dispatch_t;

/* Copies the dispatch of `inst` into *out under the registry lock so
 * concurrent unregistration cannot free the entry while it is read.
 * Returns 0 when `inst` is registered, -1 otherwise. */
int hami_instance_snapshot(VkInstance inst, hami_instance_dispatch_t *out);
hami_instance_dispatch_t *hami_instance_register(VkInstance inst, PFN_vkGetInstanceProcAddr gipa);
/* Returns how many instances are still registered afterwards. */
int hami_instance_unregister(VkInstance inst);

/* Copies the dispatch of the instance that owns physical device `phys`
 * into *out under the registry lock. Instance-level function pointers may
 * only be called with their own instance or its children, so hooks that
 * take a VkPhysicalDevice must use this instead of an arbitrary instance.
 * Returns 0 when the owner is registered, -1 otherwise. */
int hami_instance_snapshot_for(VkPhysicalDevice phys, hami_instance_dispatch_t *out);

/* Copies the dispatch of `dev` into *out under the registry lock.
 * Returns 0 when `dev` is registered, -1 otherwise. */
int hami_device_snapshot(VkDevice dev, hami_device_dispatch_t *out);
hami_device_dispatch_t *hami_device_register(VkDevice dev, VkPhysicalDevice phys, PFN_vkGetDeviceProcAddr gdpa);
void hami_device_unregister(VkDevice dev);

/* Copies the dispatch of the device that owns queue `queue` into *out under
 * the registry lock; a queue shares its device's loader dispatch key.
 * Returns 0 when found, -1 otherwise. */
int hami_device_snapshot_for_queue(VkQueue queue, hami_device_dispatch_t *out);

/* Replaces a HAMI_VK_TRANSIENT cuda_dev of `dev` with `cuda_dev`. Returns 1
 * when this call replaced it, 0 otherwise, so only one caller acts on it. */
int hami_device_resolve_cuda_dev(VkDevice dev, int cuda_dev);

#ifdef HAMI_VK_DISPATCH_TESTING
/* Test hook compiled only into unit tests. */
void hami_dispatch_test_set_lock_hold_hook(void (*hook)(void));
#endif

#endif  // SRC_VULKAN_DISPATCH_H_
