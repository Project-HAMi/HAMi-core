#ifndef SRC_VULKAN_PHYSDEV_INDEX_H_
#define SRC_VULKAN_PHYSDEV_INDEX_H_

#include <vulkan/vulkan.h>

/* Resolve the CUDA device ordinal that HAMi-core indexes limits and usage
 * by, for a VkPhysicalDevice. The Vulkan deviceUUID (from
 * VK_KHR_get_physical_device_properties2) is matched against each NVML
 * device UUID, and the NVML index is then mapped to the CUDA ordinal.
 * Returns -1 if the device could not be resolved (e.g., software rasterizer
 * or NVML unavailable); callers should treat this as "no budget enforcement
 * for this device". Only definitive results are cached, so a failure that
 * may clear (NVML not ready, no instance yet) is retried on the next call. */
int hami_vk_physdev_index(VkPhysicalDevice p);

#endif  // SRC_VULKAN_PHYSDEV_INDEX_H_
